# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 11: Uli consensus evidence and split-integrity audit.

No classifier training, no adjudication, and no automatic training-ready manifests.
Runs with the Step 1 processed Uli/Tattle CSVs and Step 10 report.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, re
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'outputs' / 'step11_uli_consensus_audit'
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = DATA / 'qamic_text_samples.csv'
ANNOTATIONS = DATA / 'qamic_individual_annotations.csv'
STEP10 = ROOT / 'outputs' / 'step10_uli_task_audit' / 'step10_report.json'

# Explicit scientific policy, independent of data outcomes.
# For majority consensus: only valid binary votes count. Ties remain unresolved.
# Single-vote labels are recorded separately, never called multi-rater consensus.
# 0.5 / NL / invalid original votes remain excluded, auditable evidence.
# The source train/test split is NEVER reassigned. All exports are diagnostic.


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError('Missing file: '+str(path))
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def require_columns(df, required, title):
    miss=sorted(set(required)-set(df.columns))
    if miss:
        raise ValueError(f'{title} missing {miss}; columns available: {list(df.columns)}')


def norm_language(s):
    t=str(s).lower().strip()
    return {'english':'en','hindi':'hi','tamil':'ta','eng':'en','hin':'hi','tam':'ta'}.get(t,t)


def norm_question(s):
    t=str(s).lower().strip()
    m=re.fullmatch(r'(?:q|question|l|level)[ _-]*([123])',t)
    if m: return 'q'+m.group(1)
    if t in ('1','2','3'):return 'q'+t
    return t


def norm_split(s):
    t=str(s).lower().strip()
    return {'training':'train','testing':'test','validation':'dev','valid':'dev',
            'development':'dev','val':'dev'}.get(t,t)


def vote_value(s):
    t=str(s).strip()
    if t.upper()=='NL':return 'NL'
    if not t:return 'OTHER'
    try: n=float(t)
    except ValueError:return 'OTHER'
    if not np.isfinite(n):return 'OTHER'
    if n==0:return '0'
    if n==1:return '1'
    if n==0.5:return '0.5'
    return 'OTHER'


def digest_text(s):
    t=' '.join(str(s).strip().casefold().split())
    return hashlib.sha256(t.encode('utf-8')).hexdigest()


def export(df,name):
    path=OUT/name
    df.to_csv(path,index=False,encoding='utf-8-sig')
    print(f'Wrote {name}: {len(df):,} rows')


def normalise_frame(df):
    df=df.loc[df.source.str.contains('uli|tattle',case=False,regex=True,na=False)].copy()
    df['language']=df.language.map(norm_language)
    df['question']=df.question.map(norm_question)
    df['original_split']=df.original_split.map(norm_split)
    df['sample_id']=df.sample_id.astype(str).str.strip()
    df=df[df.language.isin(('en','hi','ta')) & df.question.isin(('q1','q2','q3'))]
    return df

print('='*76)
print('QAMIC-Bench STEP 11 — Uli voting evidence and split-integrity audit')
print('Project:',ROOT)
print('NO TRAINING; NO NEW LABELS CLAIMED AS GOLD STANDARD')
print('='*76)

S=load_csv(SAMPLES)
A=load_csv(ANNOTATIONS)
require_columns(S,['sample_id','source','language','question','original_split','text'], 'samples')
require_columns(A,['sample_id','source','language','question','original_split',
                   'annotator_id','original_value'],'annotations')

# Validate upstream source identity if a Step 10 report is present.
step10_hash_check={}
if STEP10.is_file():
    upstream=json.loads(STEP10.read_text(encoding='utf-8-sig'))
    expected=upstream.get('source_sha256',{})
    for alias,path in [('samples',SAMPLES),('individual_annotations',ANNOTATIONS)]:
        actual=sha256(path)
        wanted=expected.get(alias)
        step10_hash_check[alias]={'expected':wanted,'actual':actual,'match':wanted==actual if wanted else None}
        if wanted and wanted!=actual:
            raise RuntimeError('Source hash differs from completed Step 10: '+alias)

S=normalise_frame(S)
A=normalise_frame(A)
if len(S)!=69788 or len(A)!=98127:
    print('NOTE: source row counts differ from earlier Step 10 report; inspect upstream files.')
if S.sample_id.eq('').any() or S.sample_id.duplicated().any():
    raise ValueError('Blank or duplicated Uli sample_id in samples source')
if A.sample_id.eq('').any():
    raise ValueError('Blank Uli annotation sample_id')
if set(A.sample_id)-set(S.sample_id):
    raise ValueError('Annotation IDs lack corresponding Uli sample rows')

# Verify metadata agreement on ID joins; never align different question files by row index.
meta=['language','question','original_split']
lookup=S.set_index('sample_id')[meta]
matched=lookup.reindex(A.sample_id)
for col in meta:
    if not (A[col].to_numpy()==matched[col].to_numpy()).all():
        raise ValueError(f'Annotation/sample metadata mismatch: {col}')

A['vote_normalized']=A.original_value.map(vote_value)
A['vote_type']=np.select([A.vote_normalized.isin(['0','1']),
                          A.vote_normalized.isin(['0.5','NL'])],
                         ['binary','special'],default='other_or_missing')
raw_value_counts=(A.groupby(['language','question','original_split',
                              'original_value','vote_normalized','vote_type'],dropna=False)
                   .size().rename('records').reset_index())
export(raw_value_counts,'vote_value_integrity.csv')

# Each sample may have multiple votes. Duplicate votes by the same annotator must
# be reported and must NOT silently inflate confidence or the majority.
A['annotator_id']=A.annotator_id.astype(str).str.strip()
blank_annotator=int(A.annotator_id.eq('').sum())
multiple=A[A.duplicated(['sample_id','annotator_id'],keep=False)].copy()
export(multiple[['sample_id','annotator_id','original_value','vote_normalized',
                 'language','question','original_split']], 'repeat_annotator_vote_rows.csv')

if blank_annotator or len(multiple):
    print('WARNING: repeated or blank annotator IDs found; affected samples are blocked from consensus.')
blocked_samples=set(multiple.sample_id) | set(A.loc[A.annotator_id.eq(''),'sample_id'])

# Fixed columns for counts, independent of observed categories.
votes=(A.groupby(['sample_id','vote_normalized']).size().unstack(fill_value=0))
for col in ['0','1','0.5','NL','OTHER']:
    if col not in votes.columns:votes[col]=0
votes=votes[['0','1','0.5','NL','OTHER']].rename(
    columns={'0':'votes_0','1':'votes_1','0.5':'votes_half',
             'NL':'votes_NL','OTHER':'votes_other'})
votes=votes.reset_index()
C=S[['sample_id','language','question','original_split','text']].merge(
    votes,on='sample_id',how='left',validate='one_to_one')
if C[['votes_0','votes_1','votes_half','votes_NL','votes_other']].isna().any().any():
    raise ValueError('Some Uli sample_ids have no annotator votes')
for col in ['votes_0','votes_1','votes_half','votes_NL','votes_other']:
    C[col]=C[col].astype(int)
C['binary_votes']=C.votes_0+C.votes_1
C['total_votes']=C.binary_votes+C.votes_half+C.votes_NL+C.votes_other
C['nonbinary_votes']=C.total_votes-C.binary_votes
C['has_special_or_other']=C.nonbinary_votes.gt(0)
C['repeat_annotator_block']=C.sample_id.isin(blocked_samples)
C['tied_valid_votes']=C.binary_votes.gt(0)&C.votes_0.eq(C.votes_1)
C['majority_vote_diagnostic']=np.select(
    [C.votes_1>C.votes_0,C.votes_0>C.votes_1],
    ['1','0'],default='UNRESOLVED')
C['vote_status']=np.select([
    C.repeat_annotator_block,
    C.binary_votes.eq(0),
    C.tied_valid_votes,
    C.binary_votes.eq(1),
    C.binary_votes.ge(2)&C.has_special_or_other,
    C.binary_votes.ge(2)],
    ['REPEATED_ANNOTATOR_BLOCKED','NO_BINARY_VOTES','BINARY_TIE',
     'SINGLE_VALID_VOTE','MULTIVOTE_WITH_NONBINARY_VOTES','MULTIVOTE_MAJORITY'],
    default='CHECK_REQUIRED')
C['agreement_fraction_among_binary_votes']=np.where(
    C.binary_votes.gt(0), np.maximum(C.votes_0,C.votes_1)/C.binary_votes.replace(0,np.nan),np.nan)
C['normalized_text_sha256']=C.text.map(digest_text)

# This is a *diagnostic* consensus table, NOT a gold-standard or training export.
# No rows are silently dropped. No source split is modified.
export(C.drop(columns='text'), 'uli_vote_consensus_DIAGNOSTIC_NO_TRAINING.csv')

profile=(C.groupby(['language','question','original_split'],dropna=False)
         .agg(samples=('sample_id','size'),
              binary_voted_samples=('binary_votes',lambda x:int((x>0).sum())),
              single_valid_vote=('vote_status',lambda x:int((x=='SINGLE_VALID_VOTE').sum())),
              multivote_majority=('vote_status',lambda x:int((x=='MULTIVOTE_MAJORITY').sum())),
              multivote_with_special=('vote_status',lambda x:int((x=='MULTIVOTE_WITH_NONBINARY_VOTES').sum())),
              tied_binary=('vote_status',lambda x:int((x=='BINARY_TIE').sum())),
              no_binary_vote=('vote_status',lambda x:int((x=='NO_BINARY_VOTES').sum())),
              repeat_annotator_block=('repeat_annotator_block','sum'),
              special_or_other_sample_count=('has_special_or_other','sum'),
              total_binary_votes=('binary_votes','sum'),
              total_nonbinary_votes=('nonbinary_votes','sum'))
         .reset_index())
export(profile,'uli_consensus_group_profile.csv')

# Intra-task cross-split exact-text duplication. Also detect across question IDs
# within the same language: a repeated post in different questions is still the
# same text, so splitting by question would not make it independent.
conflicts=[]
for grouping,keys in [('within_language_question',['language','question']),
                      ('within_language_all_questions',['language']),
                      ('all_languages_all_questions',[])]:
    if keys:
        iterator=C.groupby(keys,dropna=False)
    else:
        iterator=[('all',C)]
    for key,g in iterator:
        repeated=(g.groupby('normalized_text_sha256')
                  .original_split.nunique())
        crossing=set(repeated[repeated.gt(1)].index)
        if keys==['language','question']:
            lang,q=key
        elif keys==['language']:
            lang=key[0] if isinstance(key,tuple) else key
            q='ANY'
        else:
            lang='ANY';q='ANY'
        conflicts.append({'audit_scope':grouping,'language':lang,'question':q,
                          'cross_split_unique_text_hashes':len(crossing),
                          'cross_split_question_records':int(g.normalized_text_sha256.isin(crossing).sum()),
                          'source_splits_unchanged':True})
leak=pd.DataFrame(conflicts)
export(leak,'uli_cross_split_exact_text_audit.csv')

# Flag exact-hash records crossing splits, for quarantine REVIEW only. The original
# EDOS model/test results and Uli source records are never altered.
all_cross=C.groupby('normalized_text_sha256').original_split.nunique()
cross_set=set(all_cross[all_cross.gt(1)].index)
flagged=C.loc[C.normalized_text_sha256.isin(cross_set),
              ['sample_id','language','question','original_split','normalized_text_sha256']].copy()
export(flagged,'CROSS_SPLIT_RECORDS_FOR_INSPECTION.csv')

# Create a task register whose semantics fields remain genuinely empty; even
# unanimous annotator votes do not establish what Q1/Q2/Q3 means.
tasks=C[['language','question']].drop_duplicates().sort_values(['language','question']).reset_index(drop=True)
for field in ['original_dataset_document_url_or_path','verbatim_question_wording',
              'original_label_0_meaning','original_label_1_meaning',
              'special_0point5_meaning','special_NL_meaning',
              'source_license_and_use_restrictions','verifier_name',
              'verified_utc_date','approval_record_path']:
    tasks[field]=''
tasks['task_semantics_verified']='NO'
tasks['training_manifest_authorized']='NO'
export(tasks,'TASK_DEFINITION_AND_SEMANTICS_APPROVAL_REQUIRED.csv')

summary={
 'project':'QAMIC-Bench',
 'stage':'Step 11 — Uli diagnostic vote aggregation and split-integrity audit',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'source_sample_rows':int(len(S)),
 'source_individual_annotation_rows':int(len(A)),
 'diagnostic_consensus_rows':int(len(C)),
 'valid_binary_vote_rows':int(A.vote_type.eq('binary').sum()),
 'special_vote_rows':int(A.vote_type.eq('special').sum()),
 'other_or_missing_vote_rows':int(A.vote_type.eq('other_or_missing').sum()),
 'vote_status_counts':{str(k):int(v) for k,v in C.vote_status.value_counts().items()},
 'samples_with_binary_ties':int(C.tied_valid_votes.sum()),
 'samples_with_single_binary_vote':int(C.binary_votes.eq(1).sum()),
 'samples_with_at_least_two_binary_votes':int(C.binary_votes.ge(2).sum()),
 'samples_with_repeat_annotator_ids':int(C.repeat_annotator_block.sum()),
 'cross_split_flagged_question_records_all_languages':int(len(flagged)),
 'cross_split_unique_text_hashes_all_languages':int(len(cross_set)),
 'question_language_combinations':int(len(tasks)),
 'task_semantics_verified':False,
 'gold_standard_labels_created':False,
 'training_ready_manifests_created':False,
 'human_adjudication_performed':False,
 'retraining_performed':False,
 'test_predictions_created':False,
 'source_splits_modified':False,
 'consensus_policy':'Diagnostic strict majority of 0/1 votes; ties unresolved; one vote not multi-rater consensus; original special votes retained',
 'leakage_policy':'Flag exact-normalized text across train/test before any future task-specific training; no automatic deletion or reassignment',
 'source_sha256':{'qamic_text_samples.csv':sha256(SAMPLES),
                  'qamic_individual_annotations.csv':sha256(ANNOTATIONS)},
 'step10_hash_verification':step10_hash_check,
 'next_action':'Verify source Q1/Q2/Q3 wording and label mappings, inspect flagged text overlaps and repeat-annotator records, then approve a leakage-safe task protocol before training'
}
(OUT/'step11_report.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print('\nSTEP 11 SUMMARY')
print(json.dumps({k:summary[k] for k in [
    'source_sample_rows','source_individual_annotation_rows',
    'valid_binary_vote_rows','special_vote_rows','other_or_missing_vote_rows',
    'samples_with_binary_ties','samples_with_single_binary_vote',
    'cross_split_unique_text_hashes_all_languages','task_semantics_verified',
    'training_ready_manifests_created']},indent=2))
print('\nSUCCESS: diagnostic audit completed; training is intentionally BLOCKED pending source semantics.')
print('Please upload step11_report.json, uli_consensus_group_profile.csv, and uli_cross_split_exact_text_audit.csv')
