# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 14 — Multilingual GPU training readiness (NO TRAINING).

This script audits Step 13 candidate CSVs, preserves task/label provenance,
checks CUDA and resource bounds, and writes disabled training plans.
It does NOT approve permissions, train models, touch test predictions, or
promote tentative labels to adjudicated ground truth.
"""
from __future__ import annotations
import os, json, hashlib, math, platform, sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
S13 = ROOT / 'outputs' / 'step13_weak_label_feasibility'
S12 = ROOT / 'outputs' / 'step12_uli_protocol'
OUT = ROOT / 'outputs' / 'step14_multilingual_gpu_readiness'
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    'strict_train': S13/'CANDIDATE_strict_internal_train.csv',
    'weak_train': S13/'CANDIDATE_weak_train_only.csv',
    'strict_dev': S13/'CANDIDATE_strict_internal_dev.csv',
}
REPORT13 = S13/'step13_report.json'
PROFILE13 = S13/'step13_weak_label_feasibility_profile.csv'
REPORT12 = S12/'step12_report.json'
ASSIGN = S13/'step13_all_sample_assignments_NO_TEXT_OR_LABEL.csv'
ALL = [*FILES.values(), REPORT13, PROFILE13, REPORT12, ASSIGN]
for p in ALL:
    if not p.exists():
        raise FileNotFoundError('Required earlier-stage file missing: '+str(p))

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def readcsv(path,cols):
    d=pd.read_csv(path,dtype=str,keep_default_na=False,low_memory=False,encoding='utf-8-sig')
    missing=set(cols)-set(d.columns)
    if missing:raise ValueError(f'{path.name} missing {sorted(missing)}; found {list(d.columns)}')
    return d

with open(REPORT13,encoding='utf-8-sig') as f:r13=json.load(f)
with open(REPORT12,encoding='utf-8-sig') as f:r12=json.load(f)
if r13.get('training_approved') is not False or r13.get('licensing_verified') is not False:
    raise RuntimeError('Step 13 protocol status differs from expected unapproved state; review manually.')
if r13.get('global_train_dev_hash_overlap') != 0:
    raise RuntimeError('Step 13 global train/dev hash overlap is not zero.')
if r12.get('training_approved') is not False:
    raise RuntimeError('Step 12 is not in an unapproved state; examine revised protocol.')
if not r12.get('published_definitions_verified'):
    raise RuntimeError('Step 12 source task definitions unverified.')

required=['sample_id','text','language','question','source_split','diagnostic_target',
          'binary_votes','normalized_text_sha256','cohort','label_provenance',
          'approved_for_model_training']
frames={name:readcsv(path,required) for name,path in FILES.items()}
assign=readcsv(ASSIGN,['sample_id','source_split','cohort','normalized_text_sha256'])
profile=readcsv(PROFILE13,['language','question','strict_internal_dev_0',
                            'strict_internal_dev_1','weak_internal_train_0','weak_internal_train_1'])
for name,d in frames.items():
    if d.sample_id.duplicated().any():raise RuntimeError(f'Duplicate sample IDs in {name}')
    if not set(d.diagnostic_target).issubset({'0','1'}):raise RuntimeError(f'Nonbinary diagnostic labels in {name}')
    if not d.source_split.str.lower().eq('train').all():
        raise RuntimeError(f'Non-original-train examples in {name}')
    if d.approved_for_model_training.str.lower().ne('false').any():
        raise RuntimeError(f'An earlier candidate indicates training approved: {name}')
    if d.normalized_text_sha256.eq('').any():raise RuntimeError(f'Missing normalized hashes in {name}')
    if d.text.eq('').any():raise RuntimeError(f'Missing texts in {name}')
    expected_cohort={'strict_train':'STRICT_INTERNAL_TRAIN_CANDIDATE',
                     'weak_train':'WEAK_TRAIN_ONLY_CANDIDATE',
                     'strict_dev':'STRICT_INTERNAL_DEV_CANDIDATE'}[name]
    if not d.cohort.eq(expected_cohort).all():raise RuntimeError(f'Cohort mismatch in {name}')
    expected_provenance='SINGLE_ANNOTATOR_WEAK' if name=='weak_train' else 'MULTIANNOTATOR_MAJORITY_NOT_GOLD'
    if not d.label_provenance.eq(expected_provenance).all():
        raise RuntimeError(f'Label provenance mismatch in {name}')
    votes=pd.to_numeric(d.binary_votes,errors='raise')
    if not (votes.eq(1) if name=='weak_train' else votes.ge(2)).all():
        raise RuntimeError(f'Unexpected vote count in {name}')
    if not d.language.isin(['en','hi','ta']).all():raise RuntimeError('Unexpected language')
    if not d.question.isin(['q1','q2','q3']).all():raise RuntimeError('Unexpected question')

ids={n:set(d.sample_id) for n,d in frames.items()}
for a in ids:
    for b in ids:
        if a<b and ids[a]&ids[b]:raise RuntimeError(f'Overlapping candidate sample IDs: {a} {b}')
train_hashes=set(frames['strict_train'].normalized_text_sha256)|set(frames['weak_train'].normalized_text_sha256)
dev_hashes=set(frames['strict_dev'].normalized_text_sha256)
if train_hashes&dev_hashes:raise RuntimeError('Train–dev shared text hashes detected')
if assign.sample_id.duplicated().any():raise RuntimeError('Duplicate sample ID in assignments')
ref=assign.set_index('sample_id')
for n,df in frames.items():
    for col in ['source_split','cohort','normalized_text_sha256']:
        if not df.set_index('sample_id')[col].eq(ref.loc[df.sample_id,col]).all():
            raise RuntimeError(f'{n} disagrees with Step 13 assignments ({col})')
# No original test text or labels are loaded; only count-level report metrics are read.
if len(frames['strict_train'])!=1775 or len(frames['strict_dev'])!=411 or len(frames['weak_train'])!=44358:
    raise RuntimeError('Step 13 counts changed: inspect the previous stage before continuing.')
if len(assign)!=r13['source_Uli_question_rows']:
    raise RuntimeError('Assignment count differs from Step 13 report.')
# Sanity check strict development class values per task against frozen profile.
profile_lookup={(r.language,r.question):r for r in profile.itertuples(index=False)}
for lang in ('en','hi','ta'):
 for q in ('q1','q2','q3'):
    row=profile_lookup[(lang,q)]
    for name,fields in [
        ('strict_dev',('strict_internal_dev_0','strict_internal_dev_1')),
        ('weak_train',('weak_internal_train_0','weak_internal_train_1'))]:
        sub=frames[name]
        sub=sub[(sub.language==lang)&(sub.question==q)]
        for label,field in [('0',fields[0]),('1',fields[1])]:
            if int(sub.diagnostic_target.eq(label).sum())!=int(getattr(row,field)):
                raise RuntimeError(f'Profile vs manifest mismatch: {lang}/{q}, {name}, {label}')

# CUDA inspection is diagnostic only; inability to import does not produce a false pass.
hardware={'python':sys.version.split()[0], 'platform':platform.platform(),
          'torch_installed':False,'cuda_available':False,'gpu_name':None,
          'total_gpu_memory_gib':None,'torch_version':None,'transformers_version':None,
          'transformers_recognizes_torch':None,'hardware_ready':False,
          'error':None}
try:
 import torch
 hardware['torch_installed']=True
 hardware['torch_version']=torch.__version__
 hardware['cuda_available']=bool(torch.cuda.is_available())
 if hardware['cuda_available']:
    prop=torch.cuda.get_device_properties(0)
    hardware['gpu_name']=prop.name
    hardware['total_gpu_memory_gib']=round(prop.total_memory/(1024**3),2)
    x=torch.ones((64,64),device='cuda');torch.mm(x,x)
    torch.cuda.synchronize()
 try:
    import transformers
    from transformers.utils import is_torch_available
    hardware['transformers_version']=transformers.__version__
    hardware['transformers_recognizes_torch']=bool(is_torch_available())
 except Exception as ex:
    hardware['error']='Transformers check failed: '+repr(ex)
 hardware['hardware_ready']=bool(hardware['cuda_available'] and hardware['transformers_recognizes_torch'])
except Exception as ex:
 hardware['error']=repr(ex)

# No download or model installation is attempted.
MODEL='xlm-roberta-base'
MAX_LENGTH=128
MICRO_BATCH=2
GRAD_ACCUM=8
EFFECTIVE_BATCH=MICRO_BATCH*GRAD_ACCUM
EPOCHS=3
LR=2e-5
WEIGHT_DECAY=0.01
SEED=42
MIN_PER_CLASS_DEV=5
MIN_PER_CLASS_WEAK=30
TASKS=[]
for lang in ('en','hi','ta'):
 for q in ('q1','q2','q3'):
    sets={name:df[(df.language==lang)&(df.question==q)] for name,df in frames.items()}
    counts={name:{'total':len(s),'class_0':int((s.diagnostic_target=='0').sum()),
                  'class_1':int((s.diagnostic_target=='1').sum())} for name,s in sets.items()}
    dev_ok=min(counts['strict_dev']['class_0'],counts['strict_dev']['class_1'])>=MIN_PER_CLASS_DEV
    weak_ok=min(counts['weak_train']['class_0'],counts['weak_train']['class_1'])>=MIN_PER_CLASS_WEAK
    feasible=bool(dev_ok and weak_ok)
    total_train=counts['strict_train']['total']+counts['weak_train']['total']
    # Estimated upper-bound optimizer update count for a future one-task run.
    approx_updates=EPOCHS*math.ceil(math.ceil(total_train/MICRO_BATCH)/GRAD_ACCUM)
    plan={'language':lang,'question':q,'task_id':f'{lang}_{q}',
          'strict_train':counts['strict_train'],'weak_train':counts['weak_train'],
          'strict_dev':counts['strict_dev'],
          'strict_dev_count_check_passed':dev_ok,'weak_train_count_check_passed':weak_ok,
          'count_feasible_not_approved':feasible,
          'checkpoint_directory_if_authorized':str(OUT/'future_checkpoints'/f'{lang}_{q}'),
          'estimated_optimizer_updates_if_authorized':approx_updates,
          'training_enabled':False,
          'blockers':(['DATASET_LICENSE_UNVERIFIED','PROTOCOL_APPROVAL_MISSING']+
                       ([] if dev_ok else ['DEV_CLASS_SUPPORT_INSUFFICIENT'])+
                       ([] if weak_ok else ['WEAK_TRAIN_CLASS_SUPPORT_INSUFFICIENT']))}
    TASKS.append(plan)

configs={'research_stage':'Step 14 training readiness ONLY — NO TRAINING',
         'pretrained_encoder':MODEL,'encoder_type':'multilingual','num_labels':2,
         'max_length':MAX_LENGTH,'micro_batch':MICRO_BATCH,
         'gradient_accumulation':GRAD_ACCUM,'effective_batch':EFFECTIVE_BATCH,
         'epochs_proposed':EPOCHS,'learning_rate_proposed':LR,
         'weight_decay_proposed':WEIGHT_DECAY,'seed':SEED,
         'selection_metric_proposed':'strict internal development macro-F1',
         'proposed_baselines':['strict-only','weak-plus-strict'],
         'label_provenance_note':'Strict labels are multi-vote majority NOT expert gold; weak labels have one vote',
         'data_restriction':'No original test split for model selection; no train/test mixing',
         'early_stopping_or_checkpoint_selection':'strict internal development only',
         'source_license_approved':False,'investigator_protocol_approved':False,
         'human_expert_review_completed':False,
         'training_enabled':False,
         'caution':'Estimated steps are not measured runtime; verify CUDA memory before any authorized training'}
(OUT/'DISABLED_multilingual_training_config.json').write_text(
 json.dumps(configs,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'gpu_environment_report.json').write_text(
 json.dumps(hardware,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'DISABLED_task_training_plans.json').write_text(
 json.dumps(TASKS,ensure_ascii=False,indent=2),encoding='utf-8')
summary=pd.DataFrame([{
 'language':t['language'],'question':t['question'],
 'weak_train_total':t['weak_train']['total'],
 'strict_train_total':t['strict_train']['total'],
 'strict_dev_total':t['strict_dev']['total'],
 'strict_dev_class_0':t['strict_dev']['class_0'],
 'strict_dev_class_1':t['strict_dev']['class_1'],
 'count_feasible_not_approved':t['count_feasible_not_approved'],
 'training_enabled':False,'blockers':';'.join(t['blockers'])
} for t in TASKS])
summary.to_csv(OUT/'step14_task_training_readiness.csv',index=False,encoding='utf-8-sig')
approval_template={
 'source_version':'TO_BE_CONFIRMED_FROM_PROVIDER',
 'provider_license_or_usage_terms_link':'',
 'license_and_intended_research_use_reviewed_by_investigator':False,
 'source_overlap_cases_manually_reviewed':False,
 'single_annotator_weak_label_policy_approved':False,
 'majority_vote_not_gold_caveat_approved':False,
 'training_dev_protocol_approved':False,
 'original_test_frozen':True,
 'approved_by':'',
 'approved_on_utc':'',
 'note':'Template only; editing this record does not automatically enable training.'}
(OUT/'investigator_review_template_NOT_APPROVED.json').write_text(
 json.dumps(approval_template,ensure_ascii=False,indent=2),encoding='utf-8')
report={'project':'QAMIC-Bench','stage':'Step 14 — Multilingual GPU readiness, no fitting',
        'generated_utc':datetime.now(timezone.utc).isoformat(),
        'input_sha256':{p.name:digest(p) for p in ALL},
        'tasks_checked':len(TASKS),
        'tasks_passing_count_checks':sum(t['count_feasible_not_approved'] for t in TASKS),
        'tasks_insufficient_for_proposed_dev':[
            t['task_id'] for t in TASKS if not t['strict_dev_count_check_passed']],
        'train_dev_exact_hash_overlap':0,
        'source_test_used_for_planning':False,
        'training_performed':False,
        'training_approved':False,
        'dataset_license_verified':False,
        'models_downloaded':False,
        'cuda_environment_ready':hardware['hardware_ready'],
        'candidate_model':MODEL,
        'proposed_strict_only_vs_weak_plus_strict_ablation':True,
        'limitations':['Uli label provenance is diagnostic, not adjudicated gold',
                       'Very small Hindi strict development sets',
                       'Dataset local version/license remains unverified',
                       'No test evaluation or claim of cross-language performance'],
        'next_action':'Review license and approve protocol; train only feasible tasks via a separate explicit training stage'}
(OUT/'step14_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('='*66)
print('QAMIC-BENCH STEP 14 — READINESS AUDIT COMPLETE; NO TRAINING')
print('Output folder:',OUT)
print('GPU:',hardware['gpu_name'] or 'unavailable', 'CUDA ready:',hardware['hardware_ready'])
print(summary.to_string(index=False))
print('Tasks passing proposed count checks:',report['tasks_passing_count_checks'],'of 9')
print('Training enabled:',False)
print('Upload step14_report.json and step14_task_training_readiness.csv')
