# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 13: feasibility and prospective weak-supervision split protocol.

No model fitting, no test evaluation, no permission/licensing approval by code.
All exported manifests are PROTOCOL CANDIDATES, not released training manifests.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import hashlib, json, os
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
STEP12 = ROOT / 'outputs' / 'step12_uli_protocol'
STEP11 = ROOT / 'outputs' / 'step11_uli_consensus_audit'
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'outputs' / 'step13_weak_label_feasibility'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
DEV_FRACTION = 0.20  # frozen protocol value: not selected from test outcomes
MIN_STRICT_DEV_PER_CLASS = 5
MIN_WEAK_TRAIN_PER_CLASS = 30


def load(path, columns):
    if not path.exists():
        raise FileNotFoundError('Missing input: ' + str(path))
    df = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f'{path.name} missing columns {missing}. Available: {list(df.columns)}')
    return df


def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(1024*1024), b''):
            h.update(buf)
    return h.hexdigest()


def export(df,name):
    df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
    print(f'{name}: {len(df):,} rows')


def group_is_dev(text_hash):
    # Same source text shared by different Q1/Q2/Q3 records gets identical assignment.
    # SHA-derived pseudo-random assignment does not inspect labels or test predictions.
    val = int.from_bytes(hashlib.sha256((str(SEED)+'|'+str(text_hash)).encode('utf-8')).digest()[:8], 'big')
    return val / float(2**64) < DEV_FRACTION

print('='*74)
print('QAMIC-BENCH STEP 13 — WEAK LABEL FEASIBILITY & INTERNAL SPLIT AUDIT')
print('Root:',ROOT)
print('No training; no test-set model evaluation; no gold-label claim')
print('='*74)

SFILE = DATA/'qamic_text_samples.csv'
AFILE = DATA/'qamic_individual_annotations.csv'
CFILE = STEP11/'uli_vote_consensus_DIAGNOSTIC_NO_TRAINING.csv'
ELIG = STEP12/'all_uli_label_eligibility_AUDIT.csv'
REP12 = STEP12/'step12_report.json'
for p in (SFILE, AFILE, CFILE, ELIG, REP12):
    if not p.exists(): raise FileNotFoundError('Run Step 12 first: '+str(p))

r12 = json.loads(REP12.read_text(encoding='utf-8-sig'))
for k,p in [('samples',SFILE),('annotations',AFILE),('step11_consensus',CFILE)]:
    expected = r12.get('input_hashes',{}).get(k)
    if expected and expected != digest(p):
        raise RuntimeError(f'Step 12 input hash mismatch: {k}. Do not continue.')
if not r12.get('published_definitions_verified',False):
    raise RuntimeError('Official Uli question semantics not recorded as verified in Step 12')

samples=load(SFILE,['sample_id','source','language','question','original_split','text'])
samples=samples[samples.source.str.contains('uli|tattle',case=False,regex=True,na=False)].copy()
cons=load(CFILE,['sample_id','binary_votes','votes_0','votes_1','majority_vote_diagnostic',
                 'normalized_text_sha256','repeat_annotator_block'])
elig=load(ELIG,['sample_id','language','question','original_split','diagnostic_target',
                'binary_votes','normalized_text_sha256','cross_split_quarantine'])
if any(df.sample_id.duplicated().any() for df in (samples,cons,elig)):
    raise RuntimeError('Duplicate sample_id in source, consensus, or eligibility table')
if set(samples.sample_id)!=set(cons.sample_id) or set(cons.sample_id)!=set(elig.sample_id):
    raise RuntimeError('Step 13 sample-ID sets disagree across inputs')
if len(elig)!=69788:
    raise RuntimeError(f'Unexpected Uli record count: {len(elig)}')
M=elig.merge(samples[['sample_id','text']],on='sample_id',validate='one_to_one')
checks=cons[['sample_id','binary_votes','normalized_text_sha256','majority_vote_diagnostic']].rename(
    columns={'binary_votes':'check_binary_votes','normalized_text_sha256':'check_hash',
             'majority_vote_diagnostic':'check_label'})
M=M.merge(checks,on='sample_id',validate='one_to_one')
for col,cmp in [('binary_votes','check_binary_votes'),('normalized_text_sha256','check_hash'),
                ('diagnostic_target','check_label')]:
    if not M[col].eq(M[cmp]).all():
        raise RuntimeError(f'Step 12 and Step 11 mismatch in {col}')
M=M.drop(columns=['check_binary_votes','check_hash','check_label'])
M['binary_votes']=pd.to_numeric(M.binary_votes,errors='raise').astype(int)
M['quarantined']=M.cross_split_quarantine.str.lower().isin(['true','1','yes'])
M['source_split']=M.original_split.str.lower().replace({'training':'train','testing':'test'})
if not set(M.source_split).issubset({'train','test'}):
    raise RuntimeError(f'Unexpected Uli source split values: {set(M.source_split)}')
M['valid_label']=M.diagnostic_target.isin(['0','1'])
M['strict']=M.valid_label & M.binary_votes.ge(2) & ~M.quarantined
M['weak']=M.valid_label & M.binary_votes.eq(1) & ~M.quarantined
# Only source TRAIN gets prospective internal dev assignment. Test untouched.
M['prospective_dev_group']=M.normalized_text_sha256.map(group_is_dev)
M['internal_partition']='ORIGINAL_TEST_DO_NOT_USE_FOR_SELECTION'
train_mask=M.source_split.eq('train')
M.loc[train_mask,'internal_partition']=np.where(
    M.loc[train_mask,'prospective_dev_group'],'INTERNAL_DEV_GROUP','INTERNAL_TRAIN_GROUP')
# Dev evaluation is strict multivote only. Weak votes are training-side only.
M['cohort']='EXCLUDED_FROM_CANDIDATE'
M.loc[train_mask & M.strict & M.prospective_dev_group,'cohort']='STRICT_INTERNAL_DEV_CANDIDATE'
M.loc[train_mask & M.strict & ~M.prospective_dev_group,'cohort']='STRICT_INTERNAL_TRAIN_CANDIDATE'
M.loc[train_mask & M.weak & ~M.prospective_dev_group,'cohort']='WEAK_TRAIN_ONLY_CANDIDATE'
M.loc[train_mask & M.weak & M.prospective_dev_group,'cohort']='WEAK_DEV_GROUP_WITHHELD_FROM_EVAL_AND_TRAIN'
M.loc[M.source_split.eq('test') & M.strict,'cohort']='STRICT_ORIGINAL_TEST_HELD_OUT'

# Global text hash grouping across all 9 tasks: no train-group text leaks into dev-group.
train_groups=set(M.loc[M.internal_partition.eq('INTERNAL_TRAIN_GROUP'),'normalized_text_sha256'])
dev_groups=set(M.loc[M.internal_partition.eq('INTERNAL_DEV_GROUP'),'normalized_text_sha256'])
if train_groups & dev_groups:
    raise RuntimeError('Internal train and dev contain overlapping normalized text hashes')
source_train_groups=set(M.loc[train_mask,'normalized_text_sha256'])
source_test_groups=set(M.loc[M.source_split.eq('test'),'normalized_text_sha256'])
if (source_train_groups & source_test_groups)-set(M.loc[M.quarantined,'normalized_text_sha256']):
    raise RuntimeError('Unquarantined source train/test text overlap')

TASKS=[]
for (lang,ques),g in M.groupby(['language','question'],sort=True):
    train=g[g.source_split.eq('train')]
    test=g[g.source_split.eq('test')]
    strict_train=train[train.cohort.eq('STRICT_INTERNAL_TRAIN_CANDIDATE')]
    weak_train=train[train.cohort.eq('WEAK_TRAIN_ONLY_CANDIDATE')]
    dev=train[train.cohort.eq('STRICT_INTERNAL_DEV_CANDIDATE')]
    strict_test=test[test.cohort.eq('STRICT_ORIGINAL_TEST_HELD_OUT')]
    dev0=int(dev.diagnostic_target.eq('0').sum())
    dev1=int(dev.diagnostic_target.eq('1').sum())
    weak0=int(weak_train.diagnostic_target.eq('0').sum())
    weak1=int(weak_train.diagnostic_target.eq('1').sum())
    strict_counts=Counter(strict_train.diagnostic_target)
    weak_dev_lost=int(train.cohort.eq('WEAK_DEV_GROUP_WITHHELD_FROM_EVAL_AND_TRAIN').sum())
    strict_dev_feasible=min(dev0,dev1)>=MIN_STRICT_DEV_PER_CLASS
    weak_train_feasible=min(weak0,weak1)>=MIN_WEAK_TRAIN_PER_CLASS
    TASKS.append({
        'language':lang,'question':ques,'source_train_rows':len(train),
        'strict_internal_train':len(strict_train),
        'strict_internal_train_0':int(strict_counts.get('0',0)),
        'strict_internal_train_1':int(strict_counts.get('1',0)),
        'weak_internal_train':len(weak_train),'weak_internal_train_0':weak0,
        'weak_internal_train_1':weak1,
        'strict_internal_dev':len(dev),'strict_internal_dev_0':dev0,'strict_internal_dev_1':dev1,
        'weak_in_dev_hash_groups_withheld':weak_dev_lost,
        'original_test_strict_held_out':len(strict_test),
        'original_test_not_used_for_planning':True,
        'strict_dev_min_class_5_met':strict_dev_feasible,
        'weak_train_min_class_30_met':weak_train_feasible,
        'feasibility_flag':('BOTH_COUNTS_PASS_NOT_APPROVED' if strict_dev_feasible and weak_train_feasible
                            else 'COUNTS_INSUFFICIENT_FOR_PROPOSED_PROTOCOL')
    })
profile=pd.DataFrame(TASKS)
export(profile,'step13_weak_label_feasibility_profile.csv')

# Candidate exports are never declared approved, even if counts suffice.
base=['sample_id','text','language','question','source_split','diagnostic_target',
      'binary_votes','normalized_text_sha256','cohort']
for cohort,filename in [
    ('STRICT_INTERNAL_TRAIN_CANDIDATE','CANDIDATE_strict_internal_train.csv'),
    ('WEAK_TRAIN_ONLY_CANDIDATE','CANDIDATE_weak_train_only.csv'),
    ('STRICT_INTERNAL_DEV_CANDIDATE','CANDIDATE_strict_internal_dev.csv')
]:
    subset=M.loc[M.cohort.eq(cohort),base].sort_values('sample_id').copy()
    subset['label_provenance']=('SINGLE_ANNOTATOR_WEAK' if 'WEAK_' in cohort
                                else 'MULTIANNOTATOR_MAJORITY_NOT_GOLD')
    subset['approved_for_model_training']=False
    export(subset,filename)

# Avoid exporting test texts: test outcomes are not relevant for feasibility decisions.
export(M[['sample_id','language','question','source_split','normalized_text_sha256',
          'binary_votes','quarantined','cohort']].sort_values('sample_id'),
       'step13_all_sample_assignments_NO_TEXT_OR_LABEL.csv')
policy={
    'research_stage':'Step 13 feasibility/protocol planning, no fitting',
    'task_policy':'Separate task definitions per Q1/Q2/Q3 and language',
    'proposed_training':'Weak single-vote source-train labels may join strict majority source-train labels only with explicit investigator approval, and provenance tracked',
    'proposed_dev':'Strict multi-vote majority only from held-out 20% hash-assigned original source train; not gold standard',
    'source_test':'Never sampled into internal training or development; original partition remains locked',
    'grouping':'Global normalized text SHA256; identical texts across languages/questions share internal assignment',
    'split_seed':SEED,'dev_fraction':DEV_FRACTION,
    'split_policy_fixed_before_new_training':True,
    'minimal_count_checks':{'strict_dev_per_class':MIN_STRICT_DEV_PER_CLASS,
                            'weak_training_per_class':MIN_WEAK_TRAIN_PER_CLASS},
    'manual_checks_required':['Verify local dataset release/license and intended use',
                               'Review annotation and 0.5/NL exclusion protocol',
                               'Assess label quality of weak single-annotator rows',
                               'Check class balance and task feasibility',
                               'Freeze training hyperparameters and selection metrics',
                               'Approve training release explicitly'],
    'protocol_approved':False,
    'future_robustness':'Train-only weak-label ablations versus strict-label baselines; dev-only checkpoint selection; final untouched test once'
}
(OUT/'step13_candidate_training_protocol.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')

summary={
    'project':'QAMIC-Bench','stage':'Step 13 — Weak-label feasibility and split protocol',
    'generated_utc':datetime.now(timezone.utc).isoformat(),
    'source_Uli_question_rows':int(len(M)),
    'source_train_rows':int(train_mask.sum()),
    'source_test_rows':int((~train_mask).sum()),
    'count_by_cohort':{str(k):int(v) for k,v in M.cohort.value_counts().items()},
    'language_question_tasks':int(len(profile)),
    'tasks_passing_both_count_checks':int((profile.strict_dev_min_class_5_met & profile.weak_train_min_class_30_met).sum()),
    'tasks_with_insufficient_counts':profile.loc[~(profile.strict_dev_min_class_5_met & profile.weak_train_min_class_30_met),['language','question']].astype(str).agg('/'.join,axis=1).tolist(),
    'global_train_dev_hash_overlap':len(train_groups & dev_groups),
    'test_predictions_accessed':False,'training_performed':False,
    'training_approved':False,'licensing_verified':False,'expert_labels_created':False,
    'input_sha256':{k:digest(p) for k,p in [('samples',SFILE),('annotations',AFILE),('consensus',CFILE),('step12_eligibility',ELIG)]},
    'next_action':'Review this proposal and release/license before supervised multilingual training; no test based tuning.'
}
(OUT/'step13_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('Completed Step 13 planning. Training approved: NO')
print('Nine tasks assessed:',len(profile))
print('Tasks passing provisional count checks:',summary['tasks_passing_both_count_checks'])
print('Upload step13_report.json and step13_weak_label_feasibility_profile.csv')
