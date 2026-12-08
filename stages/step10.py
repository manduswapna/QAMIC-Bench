# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 10: Uli Hindi/Tamil question-level audit.

Requires pandas, numpy, matplotlib. No GPU, no model training. Never
conflates three question labels or invents questionnaire semantics.
"""
from __future__ import annotations
import hashlib, json, os, re
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get('QAMIC_ROOT',r'E:\QAMIC_Bench_Full_Research'))
DATA = ROOT/'data'/'processed'
OUT = ROOT/'outputs'/'step10_uli_task_audit'
OUT.mkdir(parents=True,exist_ok=True)
FIG = OUT/'figures'; FIG.mkdir(exist_ok=True)
SOURCE_SAMPLES = DATA/'qamic_text_samples.csv'
SOURCE_ANNOTATIONS = DATA/'qamic_individual_annotations.csv'

# Only adjust these mappings if the automatically inferred column names are wrong.
# The field is an EXISTING header in the CSV, not a new variable or annotation.
COLUMN_OVERRIDES = {
    'samples': {'dataset':None,'language':None,'split':None,'question':None,
                'sample_id':None,'text':None,'label':None,'text_hash':None},
    'annotations': {'dataset':None,'language':None,'split':None,'question':None,
                    'sample_id':None,'annotation':'original_value','annotator_id':None}
}
ALIASES = {
 'dataset':['dataset','source_dataset','data_source','corpus','source'],
 'language':['language','lang','language_code','lang_code'],
 'split':['split','original_split','source_split','partition','dataset_split'],
 'question':['question','question_id','question_level','task','task_id','label_level','level','subtask'],
 'sample_id':['sample_id','record_id','post_id','item_id','uid','id'],
 'text':['text','text_content','post_text','comment','content','sentence','raw_text'],
 'label':['benchmark_target','label','gold_label','majority_label','aggregated_label','target','official_label'],
 'text_hash':['text_hash','normalized_text_hash','normalized_sha256','content_hash'],
 'annotation':['annotation','annotation_value','annotator_label','raw_label','individual_label',
               'vote','rating','original_value','numeric_value','binary_label','label_value','raw_label_value','annotated_label',
               'raw_annotation','annotation_label','value','response','answer',
               'annotator_response','user_response','response_value'],
 'annotator_id':['annotator_id','annotator','worker_id','worker','rater_id','user_id']
}

def find_field(df, group, field, mandatory=False):
    manual=COLUMN_OVERRIDES[group].get(field)
    if manual:
        if manual not in df: raise ValueError(f'Override {group}.{field}={manual} not found')
        return manual
    names={re.sub(r'[^a-z0-9]','',str(c).lower()):c for c in df.columns}
    for alias in ALIASES.get(field,[]):
        key=re.sub(r'[^a-z0-9]','',alias.lower())
        if key in names:return names[key]
    if mandatory:raise ValueError(f'Cannot identify {group}.{field}; found: {list(df.columns)}')
    return None

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def save(df, name):
    path=OUT/name
    df.to_csv(path,index=False,encoding='utf-8-sig')
    print('Wrote:',path.name,'rows:',len(df))

def norm_lang(value):
    s=str(value).strip().lower()
    return {'hindi':'hi','hin':'hi','tamil':'ta','tam':'ta','english':'en','eng':'en'}.get(s,s)

def norm_question(value):
    s=str(value).strip().lower()
    m=re.search(r'(?:q(?:uestion)?|l(?:evel)?)[_\s-]*([123])\b',s)
    if m:return 'q'+m.group(1)
    if s in {'1','2','3'}:return 'q'+s
    return s

def norm_split(value):
    s=str(value).strip().lower()
    return {'validation':'dev','valid':'dev','val':'dev','development':'dev','training':'train','testing':'test'}.get(s,s)

def norm_dataset(value):return str(value).strip().lower()

def hash_text(t):
    return hashlib.sha256(' '.join(str(t).strip().lower().split()).encode('utf-8')).hexdigest()

def safe_counts(series):
    return [{'value':str(k),'n':int(v)} for k,v in series.fillna('<MISSING>').astype(str).value_counts(dropna=False).items()]

def col_map(df,group):
    fields=COLUMN_OVERRIDES[group]
    return {field:find_field(df,group,field,field in ('dataset','language','split','question','sample_id')) for field in fields}

print('QAMIC-Bench Step 10: Uli label and task audit; no training.')
print('Project:', ROOT)
for p in (SOURCE_SAMPLES,SOURCE_ANNOTATIONS):
    if not p.exists():raise FileNotFoundError(f'Expected input missing: {p}; check Step 1 outputs')

samples=pd.read_csv(SOURCE_SAMPLES,low_memory=False,dtype=str,keep_default_na=False)
annotations=pd.read_csv(SOURCE_ANNOTATIONS,low_memory=False,dtype=str,keep_default_na=False)
metadata={'samples':{'rows':len(samples),'columns':list(samples.columns)},
          'annotations':{'rows':len(annotations),'columns':list(annotations.columns)}}
with (OUT/'source_schema.json').open('w',encoding='utf8') as f:json.dump(metadata,f,indent=2,ensure_ascii=False)

try:
    sc=col_map(samples,'samples')
    ac=col_map(annotations,'annotations')
except ValueError as e:
    with (OUT/'step10_schema_blocker.txt').open('w',encoding='utf8') as f:f.write(str(e)+'\nSee source_schema.json; set COLUMN_OVERRIDES and rerun.\n')
    raise

# Ensure this is actually the Uli data. A dataset name is never inferred from language.
def is_uli(series):return series.astype(str).str.lower().str.contains(r'uli|tattle',regex=True,na=False)
S=samples.loc[is_uli(samples[sc['dataset']])].copy()
A=annotations.loc[is_uli(annotations[ac['dataset']])].copy()
if S.empty or A.empty:
    raise RuntimeError('Uli/Tattle records not found in both Step 1 tables. Check dataset mapping and source data.')
for frame,fields in ((S,sc),(A,ac)):
    frame['__lang']=frame[fields['language']].map(norm_lang)
    frame['__split']=frame[fields['split']].map(norm_split)
    frame['__q']=frame[fields['question']].map(norm_question)
    frame['__id']=frame[fields['sample_id']].astype(str).str.strip()
S=S[S['__lang'].isin(['hi','ta','en'])]
A=A[A['__lang'].isin(['hi','ta','en'])]
if S.empty or A.empty:raise RuntimeError('No recognized Uli hi/ta/en rows; check language values.')

# Audit uniqueness *within question, language, and split*: cross-question IDs can legitimately repeat.
key=['__lang','__split','__q','__id']
invalid_id=S['__id'].eq('').sum()
if invalid_id:raise RuntimeError(f'{invalid_id} Uli sample rows have blank sample IDs')
duplicates=S[S.duplicated(key,keep=False)].copy()
save(duplicates[key].sort_values(key),'duplicate_question_sample_ids.csv')
if len(duplicates):
    raise RuntimeError('Duplicate Uli question-specific sample keys; inspect duplicate_question_sample_ids.csv before using results.')

# Count annotation values without pretending specials are ordinary binary labels.
annotation_col=ac['annotation']
if annotation_col is None:
    # Discover only from actual raw value distributions, never silently choose a column.
    excluded = {v for k,v in ac.items() if k!='annotation' and v is not None}
    excluded |= {c for c in A.columns if c.startswith('__')}
    candidates=[]
    for candidate in A.columns:
        if candidate in excluded:
            continue
        values=A[candidate].astype(str).str.strip()
        nonempty=values[values.ne('')]
        if nonempty.empty:
            continue
        known=nonempty.isin(['0','1','0.5','NL'])
        fraction=float(known.mean())
        unique=set(nonempty.unique())
        if fraction>=0.95 and len(unique.intersection({'0','1'}))>=1:
            candidates.append((candidate, round(fraction,6), len(unique),
                               {str(k):int(v) for k,v in nonempty.value_counts().head(8).items()}))
    print('Raw annotation candidate fields:', candidates)
    if len(candidates)==1:
        annotation_col=candidates[0][0]
        ac['annotation']=annotation_col
        print('Detected annotation column from raw label values:',annotation_col)
    else:
        diagnostic={'annotation_columns':list(A.columns),
                    'sample_rows':A.head(3).astype(str).to_dict('records'),
                    'candidate_label_columns':candidates,
                    'required_action':'Set COLUMN_OVERRIDES["annotations"]["annotation"] to the correct existing CSV column name.'}
        with (OUT/'annotation_field_diagnostic.json').open('w',encoding='utf-8') as f:
            json.dump(diagnostic,f,indent=2,ensure_ascii=False)
        raise RuntimeError(
            'Annotation column not uniquely identified. '
            'Open outputs/step10_uli_task_audit/annotation_field_diagnostic.json, '
            'find the correct raw annotation column, and set its exact header in '
            'COLUMN_OVERRIDES["annotations"]["annotation"].')
# Important: original_value is the SOURCE annotation. Normalize only for counting,
# preserving the raw value separately. E.g. 0.0 and 0 denote the same binary vote.
A['__annotation_raw']=A[annotation_col].astype(str).str.strip()
def normalize_annotation(raw):
    s=str(raw).strip()
    if s.upper() == 'NL': return 'NL'
    try:
        x=float(s)
    except (TypeError,ValueError):
        return s if s else '<MISSING>'
    if not np.isfinite(x): return '<MISSING>'
    if x == 0: return '0'
    if x == 1: return '1'
    if x == 0.5: return '0.5'
    return s
A['__annotation']=A['__annotation_raw'].map(normalize_annotation)
A['__label_type']=np.select([A['__annotation'].isin(['0','1']),
                              A['__annotation'].isin(['0.5','NL'])],
                             ['binary','special'],default='other_or_missing')
# Cross-check the separate derived annotation_status field where available.
if 'annotation_status' in A.columns:
    mismatch=((A['annotation_status'].str.lower().eq('binary')) &
              (~A['__label_type'].eq('binary'))).sum()
    if mismatch:
        raise RuntimeError(f'{mismatch} original votes disagree with binary status; inspect source data')
ann_counts=A.groupby(['__lang','__split','__q','__annotation_raw','__annotation','__label_type'],dropna=False).size().reset_index(name='n')
ann_counts.columns=['language','split','question','raw_annotation','normalized_annotation','label_type','n']
save(ann_counts,'raw_annotation_value_counts.csv')

records=[]
for (lang,split,q),s in S.groupby(['__lang','__split','__q'],dropna=False):
    a=A[(A.__lang==lang)&(A.__split==split)&(A.__q==q)]
    row={'language':lang,'split':split,'question':q,'sample_rows':len(s),
         'distinct_sample_ids':s.__id.nunique(),'annotation_rows':len(a),
         'binary_votes':int((a.__label_type=='binary').sum()),
         'special_votes':int((a.__label_type=='special').sum()),
         'other_votes':int((a.__label_type=='other_or_missing').sum()),
         'distinct_annotation_sample_ids':a.__id.nunique(),
         'samples_without_annotation_id':len(set(s.__id)-set(a.__id)),
         'annotation_ids_without_sample':len(set(a.__id)-set(s.__id))}
    if sc['label']:
        values=s[sc['label']].astype(str).str.strip()
        row['sample_label_values_json']=json.dumps(safe_counts(values),ensure_ascii=False)
        row['sample_label_binary_fraction']=float(values.map(normalize_annotation).isin(['0','1']).mean())
    else:
        row['sample_label_values_json']='NO SAMPLE LABEL COLUMN'
        row['sample_label_binary_fraction']=None
    if sc['text']:
        txt=s[sc['text']].astype(str)
        row['blank_text_records']=int(txt.str.strip().eq('').sum())
        row['median_text_length_chars']=float(txt.str.len().median())
    records.append(row)
profile=pd.DataFrame(records).sort_values(['language','question','split'])
save(profile,'uli_question_split_profile.csv')

# Stable hash using source text where available. Explicitly avoid taking a hash
# from ambiguous IDs when the same text may occur under different question records.
if sc['text']:
    S['__text_hash']=S[sc['text']].map(hash_text)
elif sc['text_hash']:
    S['__text_hash']=S[sc['text_hash']].astype(str)
else:
    S['__text_hash']=None

alignment=[]
for (lang,split), group in S.groupby(['__lang','__split']):
    questions=sorted(group.__q.unique())
    hashes={q:set(group.loc[group.__q==q,'__text_hash'].dropna()) for q in questions}
    ids={q:set(group.loc[group.__q==q,'__id']) for q in questions}
    for i,q1 in enumerate(questions):
        for q2 in questions[i+1:]:
            alignment.append({'language':lang,'split':split,'question_a':q1,'question_b':q2,
             'a_rows':sum(group.__q==q1),'b_rows':sum(group.__q==q2),
             'shared_sample_ids':len(ids[q1]&ids[q2]),
             'shared_text_hashes':len(hashes[q1]&hashes[q2]),
             'equal_text_hash_sets':bool(hashes[q1]==hashes[q2]) if hashes[q1] and hashes[q2] else None,
             'warning':'DO NOT ROW-WISE ALIGN QUESTION FILES'})
save(pd.DataFrame(alignment),'cross_question_alignment_audit.csv')

# Exact-text cross-split audit by (language, question). Each group is counted once.
leak=[]
if S['__text_hash'].notna().any():
    for (lang,q),grp in S.groupby(['__lang','__q']):
        tr=set(grp.loc[grp.__split=='train','__text_hash'])
        te=set(grp.loc[grp.__split=='test','__text_hash'])
        de=set(grp.loc[grp.__split=='dev','__text_hash'])
        leak.append({'language':lang,'question':q,'train_test_shared_text_hashes':len(tr&te),
                     'train_dev_shared_text_hashes':len(tr&de),
                     'dev_test_shared_text_hashes':len(de&te),
                     'train_test_overlap_flag':bool(tr&te)})
save(pd.DataFrame(leak),'uli_cross_split_text_hash_overlap.csv')

# Publish only observed schema and counts. An explicit external mapping of question
# meanings is required before class labels can be interpreted as sexism/harassment.
tasks=[]
for (lang,q),gr in profile.groupby(['language','question']):
    train=gr[gr.split=='train']
    test=gr[gr.split=='test']
    reasons=[]
    if train.empty:reasons.append('no training split')
    if test.empty:reasons.append('no testing split')
    if not sc['label']:reasons.append('no sample-level label field')
    if not reasons and min(train.sample_label_binary_fraction.min(),test.sample_label_binary_fraction.min())<1:
        reasons.append('sample labels include nonbinary/unknown values')
    reasons.append('question semantics not yet independently verified from the dataset documentation')
    tasks.append({'language':lang,'question':q,
      'train_samples':int(train.sample_rows.sum()),'test_samples':int(test.sample_rows.sum()),
      'automatic_training_approved':False,'blockers_or_prerequisites':' | '.join(reasons),
      'dataset_question_exact_wording':'REQUIRES_SOURCE_DOCUMENTATION',
      'task_label_0_meaning':'NOT_VERIFIED','task_label_1_meaning':'NOT_VERIFIED',
      'human_semantic_approval':'PENDING'})
readiness=pd.DataFrame(tasks).sort_values(['language','question'])
save(readiness,'language_question_readiness_register.csv')

# Source-documentation completion form. No inferred meanings.
review=readiness[['language','question']].copy()
for col in ['source_document_url_or_path','verbatim_question_text',
            'original_label_0_definition','original_label_1_definition',
            'special_value_0point5_definition','special_value_NL_definition',
            'approval_name','approval_date','reviewer_comments']:
    review[col]=''
save(review,'TASK_SEMANTICS_REVIEW_TEMPLATE.csv')

if not profile.empty:
    view=profile[profile.language.isin(['hi','ta'])].copy()
    view['group']=view.language+' / '+view.question+' / '+view.split
    fig,ax=plt.subplots(figsize=(11,5))
    ax.bar(view.group,view.sample_rows)
    ax.set(title='Uli Hindi/Tamil question-level sample counts',ylabel='Question-specific records')
    ax.tick_params(axis='x',rotation=65,labelsize=8)
    plt.tight_layout()
    fig.savefig(FIG/'Figure1_Uli_Question_Split_Counts.png',dpi=300,bbox_inches='tight')
    plt.close(fig)

report={'project':'QAMIC-Bench','stage':'Step 10 — Uli question semantics and split audit',
    'created_utc':datetime.now(timezone.utc).isoformat(),
    'source':'Uli/Tattle from Step 1 processed CSVs',
    'samples_rows_all_datasets':int(len(samples)),'annotation_rows_all_datasets':int(len(annotations)),
    'uli_question_rows':int(len(S)),'uli_annotation_rows':int(len(A)),
    'language_counts':{k:int(v) for k,v in S.__lang.value_counts().items()},
    'question_counts':{k:int(v) for k,v in S.__q.value_counts().items()},
    'label_counts':{k:int(v) for k,v in A.__label_type.value_counts().items()},
    'sample_column_mapping':sc,'annotation_column_mapping':ac,
    'question_language_tasks':int(len(readiness)),
    'duplicate_question_sample_key_rows':int(len(duplicates)),
    'source_sha256':{'samples':sha(SOURCE_SAMPLES),'individual_annotations':sha(SOURCE_ANNOTATIONS)},
    'annotation_raw_field':'original_value','raw_values_preserved':True,
    'binary_numeric_values_normalized':True,
    'semantics_verified':False,'model_training_performed':False,
    'test_predictions_created':False,'test_results_used_for_tuning':False,
    'review_required':'Verify original Q1/Q2/Q3 definitions and permissible label mappings before any multilingual classification experiment',
    'data_caveat':'Question records are distinct units; row-wise alignment is prohibited when counts differ.'}
with (OUT/'step10_report.json').open('w',encoding='utf8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
print('\nFINAL STEP 10 PROFILE:')
print(profile[['language','split','question','sample_rows','annotation_rows','special_votes']].to_string(index=False))
print('\nReview required: question meanings still unverified. No classifier trained.')
print('Upload step10_report.json, uli_question_split_profile.csv, raw_annotation_value_counts.csv.')
