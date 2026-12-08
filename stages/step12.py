# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 12 — official Uli task definitions and guarded manifest construction.

Requires Step 1 processed CSVs, Step 10 report, and Step 11 diagnostic file.
Produces candidate manifests and protocol, not adjudicated gold labels or trained models.
Run in qamic_full. No GPU required.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, re
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'outputs' / 'step12_uli_protocol'
OUT.mkdir(parents=True, exist_ok=True)
STEP10 = ROOT / 'outputs' / 'step10_uli_task_audit' / 'step10_report.json'
STEP11 = ROOT / 'outputs' / 'step11_uli_consensus_audit'
SFILE = DATA / 'qamic_text_samples.csv'
AFILE = DATA / 'qamic_individual_annotations.csv'
CFILE = STEP11 / 'uli_vote_consensus_DIAGNOSTIC_NO_TRAINING.csv'

OFFICIAL_SOURCE = 'https://sites.google.com/view/icon2023-tattle-sharedtask/overview'
RESEARCH_PAPER = 'https://aclanthology.org/2024.woah-1.16/'
OFFICIAL_TASKS = {
 'q1': 'Is this post gendered abuse when not directed at a person of marginalized gender and sexuality?',
 'q2': 'Is the post gendered abuse when directed at a person of marginalized gender and sexuality?',
 'q3': 'Is this post explicit/aggressive?'
}
# NO hidden auto-approval. Set only AFTER an investigator reviews protocol/rows.
APPROVE_TRAINING_EXPORT = False
# Weak-label use requires separately documented approval. Default to strict multi-rater majority.
ALLOW_SINGLE_VOTE_TRAIN_ONLY = False
SEED = 42


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def load(path, needed):
    if not path.is_file(): raise FileNotFoundError(f'Missing: {path}')
    df=pd.read_csv(path,dtype=str,keep_default_na=False,low_memory=False)
    missing=set(needed)-set(df.columns)
    if missing: raise ValueError(f'{path.name}: missing {sorted(missing)}')
    return df

def export(df, filename):
    path=OUT/filename
    df.to_csv(path,index=False,encoding='utf-8-sig')
    print(f'Saved {filename}: {len(df):,} rows')

def norm_text(s): return ' '.join(str(s).strip().casefold().split())
def text_hash(s): return hashlib.sha256(norm_text(s).encode('utf8')).hexdigest()
def lang(s):
    return {'english':'en','hindi':'hi','tamil':'ta'}.get(str(s).strip().lower(),str(s).strip().lower())
def question(s):
    t=str(s).strip().lower()
    m=re.fullmatch(r'(?:q|question|label)[ _-]*([123])',t)
    if m: return 'q'+m.group(1)
    return t if t not in ('1','2','3') else 'q'+t

def split(s):
    t=str(s).strip().lower()
    return {'training':'train','validation':'dev','development':'dev','valid':'dev',
            'testing':'test','val':'dev'}.get(t,t)

print('='*75)
print('STEP 12 — ULI TASK PROTOCOL & LEAKAGE-SAFE MANIFEST CANDIDATES')
print('Project:',ROOT)
print('Source:',OFFICIAL_SOURCE)
print('No GPU training; no EDOS test reuse; no human labels fabricated')
print('='*75)
S=load(SFILE,['source','sample_id','language','question','original_split','text'])
A=load(AFILE,['source','sample_id','language','question','original_split','annotator_id','original_value'])
C=load(CFILE,['sample_id','language','question','original_split','votes_0','votes_1',
              'binary_votes','total_votes','vote_status','majority_vote_diagnostic',
              'normalized_text_sha256','repeat_annotator_block'])
S=S[S.source.str.contains('uli|tattle',case=False,regex=True,na=False)].copy()
A=A[A.source.str.contains('uli|tattle',case=False,regex=True,na=False)].copy()
for frame in [S,A,C]:
    frame['language']=frame.language.map(lang)
    frame['question']=frame.question.map(question)
    frame['original_split']=frame.original_split.map(split)
S=S[S.language.isin(['en','hi','ta']) & S.question.isin(OFFICIAL_TASKS)].copy()
A=A[A.language.isin(['en','hi','ta']) & A.question.isin(OFFICIAL_TASKS)].copy()
C=C[C.language.isin(['en','hi','ta']) & C.question.isin(OFFICIAL_TASKS)].copy()
for label,frame in [('source samples',S),('diagnostic consensus',C)]:
    if frame.sample_id.duplicated().any(): raise RuntimeError(f'Duplicate ID in {label}')
if len(S)!=len(C) or set(S.sample_id)!=set(C.sample_id):
    raise RuntimeError('Step 11 sample IDs do not exactly match source Uli samples')
if len(S)!=69788 or len(A)!=98127:
    raise RuntimeError('Unexpected Uli data counts; inspect source rather than continuing')
if STEP10.exists():
    r10=json.loads(STEP10.read_text(encoding='utf-8-sig'))
    for key,path in [('samples',SFILE),('individual_annotations',AFILE)]:
        expected=r10.get('source_sha256',{}).get(key)
        if expected and expected!=sha(path):
            raise RuntimeError(f'Step 10 hash mismatch for {key}')
R11 = STEP11/'step11_report.json'
if R11.exists():
    r11=json.loads(R11.read_text(encoding='utf-8-sig'))
    for key,path in [('qamic_text_samples.csv',SFILE),('qamic_individual_annotations.csv',AFILE)]:
        expected=r11.get('source_sha256',{}).get(key)
        if expected and expected!=sha(path):
            raise RuntimeError(f'Step 11 hash mismatch for {key}')

# Step 11 C contains no source text; one-to-one source join is verified.
joined=S[['sample_id','text','language','question','original_split']].merge(
    C.drop(columns=['text'],errors='ignore'),on='sample_id',suffixes=('_source',''),
    validate='one_to_one')
for col in ['language','question','original_split']:
    if not joined[f'{col}_source'].eq(joined[col]).all():
        raise RuntimeError('Step 11 metadata mismatch for '+col)
    joined=joined.drop(columns=f'{col}_source')
if not joined.text.map(text_hash).eq(joined.normalized_text_sha256).all():
    raise RuntimeError('Step 11 text fingerprints differ from the originals')

for col in ['binary_votes','votes_0','votes_1','total_votes']:
    joined[col]=pd.to_numeric(joined[col],errors='raise').astype(int)
joined['vote_margin']=(joined.votes_1-joined.votes_0).abs()
joined['tied_or_unresolved']=~joined.majority_vote_diagnostic.isin(['0','1'])
joined['weak_single_vote']=joined.binary_votes.eq(1) & ~joined.tied_or_unresolved
joined['strict_multivote']=joined.binary_votes.ge(2) & ~joined.tied_or_unresolved
joined['repeat_block']=joined.repeat_annotator_block.astype(str).str.lower().isin(['true','1','yes'])

# A single piece of normalized text anywhere in train/dev/test may leak across
# language and question records. Exclude every conflicting record from candidates.
split_by_hash=joined.groupby('normalized_text_sha256',sort=False).original_split.nunique()
cross_hashes=set(split_by_hash[split_by_hash.gt(1)].index)
joined['cross_split_quarantine']=joined.normalized_text_sha256.isin(cross_hashes)
joined['diagnostic_target']=joined.majority_vote_diagnostic
joined['reason']=np.select([
    joined.cross_split_quarantine,
    joined.repeat_block,
    joined.tied_or_unresolved,
    joined.strict_multivote,
    joined.weak_single_vote
],['CROSS_SPLIT_TEXT','REPEATED_ANNOTATOR','TIED_OR_NO_BINARY',
   'STRICT_MULTIVOTE_CONSENSUS','WEAK_SINGLE_ANNOTATION'],default='OTHER_INELIGIBLE')

# The conservative cohort uses only multi-rater strict majority.
joined['strict_candidate']=~joined.cross_split_quarantine & ~joined.repeat_block & joined.strict_multivote
# Optional weak label track only for train; requires explicit approval.
joined['optional_train_candidate']=joined.strict_candidate | (
    ALLOW_SINGLE_VOTE_TRAIN_ONLY & joined.original_split.eq('train') &
    ~joined.cross_split_quarantine & ~joined.repeat_block & joined.weak_single_vote)

# Very important: same text can occur more than once WITHIN one split; its
# sample IDs still cannot be scattered across future random folds.
within_dup=joined.groupby(['language','question','original_split','normalized_text_sha256']).size()
within_dup=within_dup[within_dup.gt(1)]

# Exports are explicitly CANDIDATES; no final training release by default.
record_cols=['sample_id','language','question','original_split','diagnostic_target',
             'binary_votes','total_votes','vote_margin','vote_status',
             'normalized_text_sha256','cross_split_quarantine','reason']
export(joined[record_cols], 'all_uli_label_eligibility_AUDIT.csv')
export(joined.loc[joined.cross_split_quarantine,record_cols],
       'cross_split_QUARANTINE_ALL_ROWS.csv')
export(joined.loc[~joined.strict_candidate,record_cols],
       'not_eligible_for_STRICT_multivote.csv')

rows=[]
for (language,q,spl), frame in joined.groupby(['language','question','original_split'],sort=True):
    strict=frame[frame.strict_candidate]
    candidate=strict[['sample_id','text','diagnostic_target','normalized_text_sha256',
                      'binary_votes','total_votes','vote_margin']].copy()
    candidate=candidate.rename(columns={'diagnostic_target':'provisional_binary_label'})
    candidate.insert(1,'language',language)
    candidate.insert(2,'question',q)
    candidate.insert(3,'original_split',spl)
    candidate['label_origin']='STRICT_MULTIANNOTATOR_MAJORITY_NOT_ADJUDICATED'
    candidate=candidate.sort_values('sample_id')
    export(candidate,f'CANDIDATE_STRICT_{language}_{q}_{spl}.csv')
    rows.append({'language':language,'question':q,'source_split':spl,
                 'source_rows':int(len(frame)),
                 'strict_candidates':int(len(strict)),
                 'single_vote_candidates_not_in_strict':int((frame.weak_single_vote &~frame.cross_split_quarantine).sum()),
                 'unresolved':int(frame.tied_or_unresolved.sum()),
                 'cross_split_quarantined':int(frame.cross_split_quarantine.sum()),
                 'repeat_annotator_block':int(frame.repeat_block.sum()),
                 'positive_in_strict':int(strict.diagnostic_target.eq('1').sum()),
                 'negative_in_strict':int(strict.diagnostic_target.eq('0').sum()),
                 'two_classes_available':bool(strict.diagnostic_target.nunique()==2)})
profile=pd.DataFrame(rows)
export(profile,'step12_candidate_task_split_profile.csv')

# Official question definitions are verified from shared-task documentation.
# IMPORTANT: this does not verify your particular local CSV release/version/license.
tasks=[]
for language in ('en','hi','ta'):
    for q,definition in OFFICIAL_TASKS.items():
        task_rows=profile[(profile.language==language)&(profile.question==q)]
        tasks.append({'language':language,'question':q,'official_task_wording':definition,
                      'official_value_0':'Annotator judges the specified property absent',
                      'official_value_1':'Annotator judges the specified property present',
                      'NL':'Assigned to annotator but not annotated',
                      '0.5':'NOT_DEFINED_IN_ICON_SHARED_TASK_OVERVIEW; retain unresolved',
                      'official_source_url':OFFICIAL_SOURCE,
                      'paper_url':RESEARCH_PAPER,
                      'local_release_and_license_verified':'NO',
                      'label_policy':'STRICT_MULTIVOTE_MAJORITY; no ties; one-vote excluded',
                      'training_authorized':'NO',
                      'strict_candidate_total':int(task_rows.strict_candidates.sum()),
                      'test_two_classes_available':bool(task_rows.loc[task_rows.source_split.eq('test'),
                                                          'two_classes_available'].all()) if len(task_rows.loc[task_rows.source_split.eq('test')]) else False})
export(pd.DataFrame(tasks),'Uli_OFFICIAL_TASK_REGISTER.csv')

protocol={
 'project':'QAMIC-Bench',
 'stage':'Step 12 — Official Uli task semantics and protocol candidate audit',
 'generated_utc':datetime.now(timezone.utc).isoformat(),
 'source_documentation':{'shared_task_overview':OFFICIAL_SOURCE,
                         'peer_reviewed_paper':RESEARCH_PAPER},
 'official_question_definitions':OFFICIAL_TASKS,
 'official_label_values':{'0':'Task property absent','1':'Task property present',
                          'NL':'Assigned but not annotated',
                          '0.5':'Unspecified in cited overview: retained and excluded'},
 'consensus':'Strict multiannotator binary majority, no ties, no duplicate annotator IDs',
 'single_vote_training':ALLOW_SINGLE_VOTE_TRAIN_ONLY,
 'single_vote_evaluation':False,
 'source_splits_preserved':True,
 'cross_split_policy':'Exclude all normalized-hash groups appearing in multiple source splits from all candidate manifests; preserve quarantined rows',
 'within_split_duplicates':'Keep source-group membership; avoid splitting matching hashes across any later training folds',
 'task_separation':'Nine language/question tasks; do not mix targets across questions',
 'published_definitions_verified':True,
 'local_dataset_version_license_verified':False,
 'independently_adjudicated_ground_truth':False,
 'training_approved':False,
 'training_performed':False,
 'test_metrics_computed':False,
 'manual_review_required':[
   'Check exact dataset version and distribution license against Uli provider',
   'Inspect quarantined exact-text overlaps and provenance',
   'Review handling of 0.5, NL, disagreements and single-vote labels',
   'Approve policy and dataset release before any model fitting',
   'Document model selection using development data only; retain test as final holdout'
 ],
 'input_hashes':{'samples':sha(SFILE),'annotations':sha(AFILE),
                 'step11_consensus':sha(CFILE)},
 'counts':{'samples':int(len(joined)),'annotations':int(len(A)),
           'cross_split_text_hashes':int(len(cross_hashes)),
           'quarantined_rows':int(joined.cross_split_quarantine.sum()),
           'strict_candidate_rows':int(joined.strict_candidate.sum()),
           'weak_single_vote_samples':int(joined.weak_single_vote.sum()),
           'unresolved_samples':int(joined.tied_or_unresolved.sum()),
           'within_split_repeated_hash_groups':int(len(within_dup))}
}
(OUT/'step12_report.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')

# Never allow a filename suggesting approved training data without explicit
# investigator approval. This implementation intentionally does not generate it.
if APPROVE_TRAINING_EXPORT:
    raise RuntimeError('Approval is a separate signed protocol workflow; do not flip this flag to bypass review.')
print('\nSUMMARY:',json.dumps(protocol['counts'],indent=2))
print('ALL TASK-SPECIFIC CSV FILES ARE PROVISIONAL CANDIDATES, NOT GOLD LABELS.')
print('No training, predictions, test performance, or investigator approval claimed.')
print('Upload step12_report.json and step12_candidate_task_split_profile.csv')
