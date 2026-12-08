# ============================================================================
# QAMIC-BENCH — STEP 7
# POST-HOC NEAR-DUPLICATE AUDIT, TEXT ROBUSTNESS DESCRIPTIVES, ERROR ANALYSIS
# ============================================================================
# Standalone: run once from E:\QAMIC_Bench_Full_Research (no GPU/retraining).
# Dependencies: numpy pandas scipy scikit-learn matplotlib
# Read-only inputs; no change to frozen predictions/splits/model selection.
# No raw text is exported by default (only sample IDs and hashed references).
# Similarity flags are diagnostic, NOT definitive proof of data leakage.
# ============================================================================

from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, platform, re, sys, time, unicodedata

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)

ROOT = Path(r'E:\QAMIC_Bench_Full_Research') if Path(r'E:\QAMIC_Bench_Full_Research').exists() else Path.cwd()
STEP4 = ROOT / 'outputs' / 'step4_benchmark'
STEP5 = ROOT / 'outputs' / 'step5_edos_baselines'
PRED = STEP5 / 'predictions'
OUT = ROOT / 'outputs' / 'step7_leakage_robustness'
FIG = OUT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
REFERENCE_SPLITS = ('train','dev')
SIM_THRESHOLDS = (0.80, 0.90, 0.95)
SIM_TOPK_PER_SPLIT = 1
BATCH_SIZE = 64                 # lower to 32 if system RAM is limited
CHAR_NGRAM_RANGE = (3, 5)
MAX_FEATURES = 85000
MIN_DF = 2
INCLUDE_RAW_TEXT_IN_OUTPUTS = False    # keep False for research data privacy
MIN_SLICE_N = 30
MODEL_NAMES = ('DistilBERT','LinearSVM','LogisticRegression')


def file_sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def save_csv(df,name):
    p = OUT/name
    df.to_csv(p,index=False,encoding='utf-8-sig')
    print('Saved',name,'rows=',len(df),flush=True)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight')
    plt.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    plt.close()


def norm(text):
    text = unicodedata.normalize('NFC',str(text))
    return ' '.join(text.split())


def sha_text(text):
    return hashlib.sha256(norm(text).encode('utf-8')).hexdigest()


def normalized_alnum(text):
    return ''.join(ch for ch in unicodedata.normalize('NFKC',str(text)).casefold() if ch.isalnum())


def ngram_jaccard(a,b,n=3):
    a=normalized_alnum(a); b=normalized_alnum(b)
    sa={a[i:i+n] for i in range(max(0,len(a)-n+1))} if len(a)>=n else ({a} if a else set())
    sb={b[i:i+n] for i in range(max(0,len(b)-n+1))} if len(b)>=n else ({b} if b else set())
    if not sa and not sb: return np.nan
    return len(sa&sb)/len(sa|sb)


def require_columns(df, columns, label):
    missing=set(columns)-set(df.columns)
    if missing: raise ValueError(f'{label} missing columns: {sorted(missing)}')


print('='*74)
print('QAMIC-BENCH STEP 7 — POST-HOC LEAKAGE AND ERROR AUDIT')
print('Root:',ROOT)
print('Outputs:',OUT)
print('='*74)

# 1. Validate source files and frozen prediction alignment.
manifest_paths={s: STEP4 / f'edos_{s if s!="dev" else "dev"}_eligible.csv' for s in REFERENCE_SPLITS+('test',)}
manifest_paths['train']=STEP4/'edos_training_eligible.csv'
pred_paths={m:PRED/f'{m}_test_predictions.csv' for m in MODEL_NAMES}
paths={**{f'manifest_{s}':p for s,p in manifest_paths.items()},**{f'pred_{m}':p for m,p in pred_paths.items()}}
for label,p in paths.items():
    if not p.is_file(): raise FileNotFoundError(f'{label}: {p}')
checksums={label:file_sha(p) for label,p in paths.items()}

frames={}
for split,p in manifest_paths.items():
    d=pd.read_csv(p,dtype={'sample_id':str,'text_hash':str},low_memory=False)
    require_columns(d,['sample_id','text','text_hash','original_split','benchmark_target','model_eligible'],str(p))
    if d.sample_id.duplicated().any(): raise ValueError(f'Duplicate IDs in {split}')
    if not d.original_split.eq(split).all(): raise ValueError(f'Split mismatch: {split}')
    if not d.model_eligible.astype(str).str.lower().eq('true').all(): raise ValueError(f'Ineligible rows in {split}')
    d['benchmark_target']=pd.to_numeric(d.benchmark_target,errors='coerce')
    if not d.benchmark_target.isin([0,1]).all(): raise ValueError(f'Invalid labels in {split}')
    if d.text.isna().any() or d.text.astype(str).str.strip().eq('').any(): raise ValueError(f'Empty text in {split}')
    if not (d.text.astype(str).map(sha_text)==d.text_hash.astype(str)).all():
        raise ValueError(f'Original text hashes do not agree with text in {split}')
    d['benchmark_target']=d.benchmark_target.astype(int)
    frames[split]=d.sort_values('sample_id').reset_index(drop=True)
    print(f'{split}: {len(d):,} records',flush=True)

for a,b in [('train','dev'),('train','test'),('dev','test')]:
    if set(frames[a].text_hash)&set(frames[b].text_hash):
        raise RuntimeError(f'Exact-text split overlap remains: {a}/{b}')

predictions={}
for m,p in pred_paths.items():
    d=pd.read_csv(p,dtype={'sample_id':str,'text_hash':str})
    require_columns(d,['sample_id','text_hash','y_true','y_pred','positive_score'],m)
    if d.sample_id.duplicated().any(): raise ValueError(f'Duplicate predictions: {m}')
    if set(d.sample_id)!=set(frames['test'].sample_id): raise ValueError(f'Mismatched ID inventory: {m}')
    d=d.set_index('sample_id').loc[frames['test'].sample_id].reset_index()
    if not d.text_hash.astype(str).eq(frames['test'].text_hash.astype(str)).all():
        raise ValueError(f'Text hashes mismatched for model {m}')
    if not pd.to_numeric(d.y_true,errors='coerce').eq(frames['test'].benchmark_target).all():
        raise ValueError(f'True labels mismatched for model {m}')
    for col in ('y_true','y_pred','positive_score'):
        d[col]=pd.to_numeric(d[col],errors='coerce')
        if d[col].isna().any(): raise ValueError(f'Missing {col} in {m}')
    if not d.y_pred.isin([0,1]).all(): raise ValueError(f'Nonbinary predictions in {m}')
    if 'split' in d and not d['split'].eq('test').all(): raise ValueError(f'Unexpected split in {m}')
    predictions[m]=d
    print(m,'predictions aligned:',len(d),flush=True)

# 2. Deterministic char n-gram TF-IDF similarity. Vocabulary fitted WITHOUT test.
reference=pd.concat([frames['train'],frames['dev']],ignore_index=True)
reference['reference_split']=reference['original_split']
test=frames['test']
print('Fitting character TF-IDF on TRAIN + DEV only...',flush=True)
start=time.perf_counter()
vectorizer=TfidfVectorizer(analyzer='char',ngram_range=CHAR_NGRAM_RANGE,
    min_df=MIN_DF,max_features=MAX_FEATURES,lowercase=True,sublinear_tf=True,
    dtype=np.float32,norm='l2')
ref_vec=vectorizer.fit_transform(reference.text.astype(str)).tocsr()
test_vec=vectorizer.transform(test.text.astype(str)).tocsr()
print('TF-IDF features',ref_vec.shape[1],'fit seconds',round(time.perf_counter()-start,2),flush=True)

# Preserve original reference split and never mutate the source manifest.
ref_by_split={s:np.flatnonzero(reference.reference_split.to_numpy()==s) for s in REFERENCE_SPLITS}
nearest={s:{'index':np.full(len(test),-1,dtype=np.int64),
             'similarity':np.full(len(test),np.nan,dtype=float)} for s in REFERENCE_SPLITS}

for s in REFERENCE_SPLITS:
    ix=ref_by_split[s]
    print(f'Computing nearest {s} neighbors: {len(ix):,} candidates...',flush=True)
    sub=ref_vec[ix]
    for start_i in range(0,len(test),BATCH_SIZE):
        end_i=min(start_i+BATCH_SIZE,len(test))
        # Dense batch x reference comparison, NOT entire 4k x 16k matrix.
        scores=(test_vec[start_i:end_i] @ sub.T).toarray()
        best_local=np.argmax(scores,axis=1)
        row_idx=np.arange(len(best_local))
        nearest[s]['index'][start_i:end_i]=ix[best_local]
        nearest[s]['similarity'][start_i:end_i]=scores[row_idx,best_local]
        if end_i%640==0 or end_i==len(test):
            print(f'  {s}: {end_i:,}/{len(test):,}',flush=True)

# 3. Export nearest-neighbor diagnostics, but no post bodies.
near=test[['sample_id','text_hash','benchmark_target']].copy().rename(columns={
    'text_hash':'test_text_hash','benchmark_target':'test_official_label'})
for s in REFERENCE_SPLITS:
    ids=nearest[s]['index']
    rows=reference.iloc[ids].reset_index(drop=True)
    near[f'{s}_nearest_sample_id']=rows.sample_id.to_numpy()
    near[f'{s}_nearest_text_hash']=rows.text_hash.to_numpy()
    near[f'{s}_nearest_label']=rows.benchmark_target.to_numpy()
    near[f'{s}_cosine_similarity']=nearest[s]['similarity']
    near[f'{s}_char3_jaccard']=[
        ngram_jaccard(a,b) for a,b in zip(test.text.to_numpy(),rows.text.to_numpy())]
    near[f'{s}_different_label_nearest']=(
        near['test_official_label']!=near[f'{s}_nearest_label'])

arr=np.column_stack([near['train_cosine_similarity'],near['dev_cosine_similarity']])
which=np.argmax(arr,axis=1)
near['nearest_reference_split']=np.where(which==0,'train','dev')
near['nearest_reference_similarity']=arr[np.arange(len(near)),which]
near['nearest_reference_sample_id']=np.where(
    which==0,near['train_nearest_sample_id'],near['dev_nearest_sample_id'])
near['nearest_reference_text_hash']=np.where(
    which==0,near['train_nearest_text_hash'],near['dev_nearest_text_hash'])
near['nearest_reference_label']=np.where(
    which==0,near['train_nearest_label'],near['dev_nearest_label'])
near['nearest_reference_label_conflict']=(
    near['test_official_label']!=near['nearest_reference_label'])
near['near_duplicate_band']=pd.cut(
    near['nearest_reference_similarity'],
    bins=[-0.000001,.5,.8,.9,.95,1.000001],
    labels=['<0.50','0.50–<0.80','0.80–<0.90','0.90–<0.95','>=0.95'],
    right=False,include_lowest=True).astype(str)
for threshold in SIM_THRESHOLDS:
    near[f'candidate_near_duplicate_ge_{threshold:.2f}']=(
        near.nearest_reference_similarity>=threshold)
if INCLUDE_RAW_TEXT_IN_OUTPUTS: near['test_text']=test.text.to_numpy()
save_csv(near,'near_duplicate_nearest_neighbors.csv')

similarity_summary=[]
for threshold in SIM_THRESHOLDS:
    mask=near.nearest_reference_similarity>=threshold
    similarity_summary.append({'cosine_threshold':threshold,
      'flagged_test_records':int(mask.sum()),
      'fraction_of_test':float(mask.mean()),
      'flagged_with_nearest_label_conflict':int((mask&near.nearest_reference_label_conflict).sum()),
      'train_neighbor_flagged':int((mask&near.nearest_reference_split.eq('train')).sum()),
      'dev_neighbor_flagged':int((mask&near.nearest_reference_split.eq('dev')).sum())})
save_csv(pd.DataFrame(similarity_summary),'similarity_threshold_summary.csv')

# 4. Independently auditable descriptive characteristics and model errors.
analysis=near[['sample_id','test_text_hash','test_official_label',
               'nearest_reference_similarity','near_duplicate_band',
               'nearest_reference_split','nearest_reference_label_conflict']].copy()
txt=test.text.astype(str)
analysis['char_length']=txt.str.len().to_numpy()
analysis['word_count']=txt.str.split().str.len().to_numpy()
analysis['contains_url']=txt.str.contains(r'https?://|www\.',case=False,regex=True).to_numpy()
analysis['contains_mention']=txt.str.contains(r'@[A-Za-z0-9_]+',regex=True).to_numpy()
analysis['contains_hashtag']=txt.str.contains(r'#[A-Za-z0-9_]+',regex=True).to_numpy()
analysis['contains_repeated_punctuation']=txt.str.contains(r'[!?.,]{3,}',regex=True).to_numpy()
analysis['contains_digit']=txt.str.contains(r'\d',regex=True).to_numpy()
analysis['length_band']=pd.cut(analysis.char_length,
    bins=[-1,40,100,200,500,np.inf],
    labels=['0–40','41–100','101–200','201–500','>500']).astype(str)

for m,d in predictions.items():
    analysis[f'{m}_pred']=d.y_pred.astype(int).to_numpy()
    analysis[f'{m}_score']=d.positive_score.to_numpy()
    analysis[f'{m}_correct']=(d.y_pred.astype(int).to_numpy()==test.benchmark_target.to_numpy())
    analysis[f'{m}_error_type']=np.select([
        (test.benchmark_target.to_numpy()==1)&(d.y_pred.to_numpy()==0),
        (test.benchmark_target.to_numpy()==0)&(d.y_pred.to_numpy()==1)],
        ['FN','FP'],default='correct')

analysis['all_three_wrong']=(~analysis[[f'{m}_correct' for m in MODEL_NAMES]]).all(axis=1)
analysis['only_distilbert_correct']=(analysis.DistilBERT_correct & ~analysis.LinearSVM_correct & ~analysis.LogisticRegression_correct)
analysis['distilbert_wrong_both_classical_correct']=(~analysis.DistilBERT_correct & analysis.LinearSVM_correct & analysis.LogisticRegression_correct)
save_csv(analysis,'per_sample_error_diagnostics.csv')

metrics_rows=[]
y=test.benchmark_target.to_numpy()
for m in MODEL_NAMES:
    p=analysis[f'{m}_pred'].to_numpy()
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    metrics_rows.append({'model':m,'n':len(y),'accuracy':accuracy_score(y,p),
        'macro_f1':f1_score(y,p,average='macro',labels=[0,1],zero_division=0),
        'positive_recall':tp/(tp+fn),'positive_precision':tp/(tp+fp) if tp+fp else np.nan,
        'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)})
metrics_df=pd.DataFrame(metrics_rows)
save_csv(metrics_df,'independent_test_metrics.csv')

error_counts=[]
for m in MODEL_NAMES:
    for error_type,count in analysis[f'{m}_error_type'].value_counts().items():
        error_counts.append({'model':m,'outcome':error_type,'count':int(count)})
save_csv(pd.DataFrame(error_counts),'error_type_counts.csv')

# Slice metrics: descriptive post-hoc error discovery; no performance claim
# from groups with <30 examples. No model recalibration or test tuning.
slice_rows=[]
slice_specs={
    'length_band':analysis['length_band'],
    'near_duplicate_band':analysis['near_duplicate_band'],
    'contains_url':analysis['contains_url'].map({True:'yes',False:'no'}),
    'contains_mention':analysis['contains_mention'].map({True:'yes',False:'no'}),
    'contains_hashtag':analysis['contains_hashtag'].map({True:'yes',False:'no'}),
    'contains_digit':analysis['contains_digit'].map({True:'yes',False:'no'}),
    'official_class':analysis['test_official_label'].map({0:'not_sexist',1:'sexist'})
}
for feature, values in slice_specs.items():
    for value in sorted(values.dropna().unique(),key=str):
        ix=np.flatnonzero(values.to_numpy()==value)
        if len(ix)<MIN_SLICE_N: continue
        yy=y[ix]
        for m in MODEL_NAMES:
            pp=analysis[f'{m}_pred'].to_numpy()[ix]
            pos=np.count_nonzero(yy==1)
            neg=len(yy)-pos
            slice_rows.append({'feature':feature,'value':str(value),'model':m,
                'n':len(ix),'positive_count':int(pos),'negative_count':int(neg),
                'accuracy':accuracy_score(yy,pp),
                'macro_f1':f1_score(yy,pp,average='macro',labels=[0,1],zero_division=0),
                'positive_recall':float(np.mean(pp[yy==1]==1)) if pos else np.nan,
                'false_positive_rate':float(np.mean(pp[yy==0]==1)) if neg else np.nan,
                'single_class_slice':bool(pos==0 or neg==0)})
slices=pd.DataFrame(slice_rows)
save_csv(slices,'descriptive_slice_metrics.csv')

# 5. Visualization; Agg backend avoids notebook FigureCanvasAgg warnings.
fig,ax=plt.subplots(figsize=(9,5))
for s in REFERENCE_SPLITS:
    ax.hist(near[f'{s}_cosine_similarity'],bins=np.linspace(0,1,31),alpha=.5,label=s)
ax.set(title='Maximum test-to-reference text similarity',xlabel='Character TF-IDF cosine similarity',ylabel='Test records')
ax.legend();save_fig('Figure1_TrainDev_Similarity_Distribution')

fig,ax=plt.subplots(figsize=(8,5))
ax.bar([str(i['cosine_threshold']) for i in similarity_summary],
       [i['flagged_test_records'] for i in similarity_summary])
ax.set(title='Post-hoc near-duplicate candidate counts',xlabel='Cosine threshold',ylabel='Flagged EDOS test records')
save_fig('Figure2_Similarity_Thresholds')

fig,ax=plt.subplots(figsize=(9,5))
metric_plot=metrics_df.set_index('model')[['accuracy','macro_f1']]
metric_plot.plot(kind='bar',ax=ax)
ax.set(title='Frozen model performance — descriptive only',ylabel='Score',ylim=(0,1),xlabel='Model')
ax.tick_params(axis='x',rotation=15)
save_fig('Figure3_Frozen_Model_Metrics')

fig,ax=plt.subplots(figsize=(9,5))
errors=pd.DataFrame(error_counts).pivot(index='model',columns='outcome',values='count').fillna(0)
errors[[c for c in ['FN','FP'] if c in errors.columns]].plot(kind='bar',ax=ax)
ax.set(title='False positives and false negatives',ylabel='Test samples',xlabel='Model')
ax.tick_params(axis='x',rotation=15)
save_fig('Figure4_Error_Counts')

fig,ax=plt.subplots(figsize=(10,5))
subset=slices[(slices.feature=='near_duplicate_band') & (slices.model=='DistilBERT')]
if not subset.empty:
    ax.bar(subset['value'],subset['accuracy'])
ax.set(title='DistilBERT accuracy by test-to-reference similarity band (post hoc)',
       xlabel='Nearest-reference cosine band',ylabel='Accuracy',ylim=(0,1))
ax.tick_params(axis='x',rotation=15)
save_fig('Figure5_SimilarityBand_Accuracy')

fig,ax=plt.subplots(figsize=(9,5))
subset=slices[(slices.feature=='length_band') & (slices.model=='DistilBERT')]
if not subset.empty:
    ax.bar(subset['value'],subset['accuracy'])
ax.set(title='DistilBERT accuracy by character length (post hoc)',
       xlabel='Character-length band',ylabel='Accuracy',ylim=(0,1))
save_fig('Figure6_LengthBand_Accuracy')

# 6. Final immutable-input audit. Note no near duplicates are automatically
# removed: frozen test evaluation cannot be retrospectively redefined.
report={
    'project':'QAMIC-Bench',
    'stage':'Step 7 — Post-hoc Near-Duplicate and Error Audit',
    'created_utc':datetime.now(timezone.utc).isoformat(),
    'source':'EDOS',
    'train_samples':len(frames['train']),
    'dev_samples':len(frames['dev']),
    'test_samples':len(test),
    'models_evaluated':list(MODEL_NAMES),
    'source_file_sha256':checksums,
    'exact_text_split_overlap':0,
    'similarity_method':'character 3–5 gram TF-IDF cosine, train+dev vocabulary, max 85000 features',
    'near_duplicate_thresholds':list(SIM_THRESHOLDS),
    'threshold_summary':similarity_summary,
    'nearest_reference_label_conflicts':int(near.nearest_reference_label_conflict.sum()),
    'error_agreement_counts':{
        'all_three_wrong':int(analysis.all_three_wrong.sum()),
        'only_distilbert_correct':int(analysis.only_distilbert_correct.sum()),
        'distilbert_wrong_both_classical_correct':int(analysis.distilbert_wrong_both_classical_correct.sum())
    },
    'model_metrics':metrics_df.to_dict(orient='records'),
    'retraining_performed':False,
    'test_predictions_unchanged':True,
    'posthoc_slice_analysis_only':True,
    'raw_text_exported':INCLUDE_RAW_TEXT_IN_OUTPUTS,
    'method_limitations':[
        'Character cosine similarity is heuristic; candidates require manual review',
        'Nearest-neighbor label conflicts are not necessarily annotation errors',
        'Distinct non-identical texts may describe the same event; not exhaustively detected',
        'No test-set threshold selection or model optimization is permitted',
        'EDOS analysis is English text-only, not multimodal robustness',
        'No independently annotated perturbation/cross-platform test set was supplied'
    ],
    'next_action':'Manual review of flagged nearest-neighbor pairs using locally held text; protocol-preserving robustness evaluation'
}
with open(OUT/'step7_report.json','w',encoding='utf-8') as f:
    json.dump(report,f,indent=2,ensure_ascii=False)

print('\n'+'='*74)
print('STEP 7 COMPLETE — DIAGNOSTIC AUDIT, NO RETRAINING')
print('='*74)
print(metrics_df[['model','accuracy','macro_f1','fn','fp']].to_string(index=False))
print('Near-duplicate candidate counts:',[(x['cosine_threshold'],x['flagged_test_records']) for x in similarity_summary])
print('Error-pattern counts:',report['error_agreement_counts'])
print('Report:',OUT/'step7_report.json')
print('Other outputs:',OUT)
