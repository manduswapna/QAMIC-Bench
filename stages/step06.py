# QAMIC-BENCH — STEP 6: VERIFIED PAIRED MODEL EVALUATION
# Complete standalone analysis; NO retraining, NO GPU required.
# Reads three saved Step 5 test-prediction CSVs, cross-verifies IDs/labels,
# computes real metrics, paired exact McNemar tests, paired bootstrap CIs,
# per-class errors, and 8 publication-quality figures.

from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone
import json, hashlib, platform, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # saves PNG/PDF without FigureCanvasAgg show warnings
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
  confusion_matrix, roc_auc_score, average_precision_score, roc_curve,
  precision_recall_curve, classification_report, ConfusionMatrixDisplay)
from scipy.stats import binomtest

ROOT = Path(r'E:\QAMIC_Bench_Full_Research')
SOURCE = ROOT / 'outputs' / 'step5_edos_baselines' / 'predictions'
OUT = ROOT / 'outputs' / 'step6_statistical_validation'
FIG = OUT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
BOOTSTRAP_REPS = 2000
MODELS = ['DistilBERT','LinearSVM','LogisticRegression']

print('='*75)
print('QAMIC-BENCH STEP 6 — INDEPENDENT PAIRED RESULTS VERIFICATION')
print('='*75)
print('Predictions source:', SOURCE)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def csv_out(df,name):
    df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
    print('Saved',name,'rows:',len(df))

def figure(name):
    plt.tight_layout()
    plt.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight')
    plt.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    plt.close()

required={'sample_id','text_hash','split','model','y_true','y_pred','positive_score'}
dfs={}
file_hashes={}
for name in MODELS:
    file=SOURCE/(name+'_test_predictions.csv')
    if not file.exists():raise FileNotFoundError(f'Required saved predictions missing: {file}')
    d=pd.read_csv(file,dtype={'sample_id':'string','text_hash':'string','model':'string','split':'string'})
    if not required.issubset(d.columns):raise ValueError(f'{name}: missing {required-set(d.columns)}')
    if len(d)!=4000:raise ValueError(f'{name}: expected 4000 EDOS test records, got {len(d)}')
    if d[list(required)].isna().any().any():raise ValueError(f'{name}: missing prediction data')
    if d.sample_id.duplicated().any():raise ValueError(f'{name}: duplicate sample IDs')
    if not d['split'].eq('test').all():raise ValueError(f'{name}: non-test rows')
    if not d['model'].eq(name).all():raise ValueError(f'{name}: incorrect model labels')
    for c in ['y_true','y_pred']:
        d[c]=pd.to_numeric(d[c],errors='raise')
        if not d[c].isin([0,1]).all():raise ValueError(f'{name}: invalid {c}')
        d[c]=d[c].astype('int64')
    d['positive_score']=pd.to_numeric(d['positive_score'],errors='raise')
    if not np.isfinite(d.positive_score).all():raise ValueError(f'{name}: invalid scores')
    if name!='LinearSVM' and not d.positive_score.between(0,1).all():
        raise ValueError(f'{name}: expected calibrated-format probability in [0,1]')
    d=d.sort_values('sample_id').reset_index(drop=True)
    dfs[name]=d
    file_hashes[name]=sha256(file)

ref=dfs['DistilBERT']
for name,d in dfs.items():
    for col in ['sample_id','text_hash','y_true','split']:
        if not np.array_equal(d[col].to_numpy(),ref[col].to_numpy()):
            raise ValueError(f'{name}: {col} differs; paired testing unsafe')
print('Matched 4,000 IDs, fingerprints, splits, and labels across all 3 models: PASS')

labels=ref.y_true.to_numpy()
assert set(np.unique(labels))=={0,1}
model_arrays={m:dfs[m].y_pred.to_numpy() for m in MODELS}
score_arrays={m:dfs[m].positive_score.to_numpy() for m in MODELS}

# 1. Exact independently computed performance metrics
metrics=[]
class_rows=[]
cm_rows=[]
for name in MODELS:
    pred=model_arrays[name];score=score_arrays[name]
    p,r,f,s=precision_recall_fscore_support(labels,pred,labels=[0,1],zero_division=0)
    cm=confusion_matrix(labels,pred,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    metrics.append({'model':name,'samples':len(labels),'accuracy':accuracy_score(labels,pred),
        'macro_precision':float(p.mean()),'macro_recall':float(r.mean()),'macro_f1':float(f.mean()),
        'positive_precision':float(p[1]),'positive_recall':float(r[1]),'positive_f1':float(f[1]),
        'roc_auc':roc_auc_score(labels,score),'average_precision':average_precision_score(labels,score),
        'true_negative':int(tn),'false_positive':int(fp),'false_negative':int(fn),'true_positive':int(tp)})
    for cls,clsname in [(0,'Not sexist'),(1,'Sexist')]:
        class_rows.append({'model':name,'class':clsname,'precision':p[cls],
                           'recall':r[cls],'f1':f[cls],'support':int(s[cls])})
    for actual in [0,1]:
        for predicted in [0,1]:
            cm_rows.append({'model':name,'actual':actual,'predicted':predicted,
                            'count':int(cm[actual,predicted])})
metric_df=pd.DataFrame(metrics)
csv_out(metric_df,'verified_test_metrics.csv')
csv_out(pd.DataFrame(class_rows),'per_class_metrics.csv')
csv_out(pd.DataFrame(cm_rows),'confusion_matrix_counts.csv')
print('\nINDEPENDENTLY RECOMPUTED TEST METRICS')
print(metric_df[['model','accuracy','macro_f1','positive_recall','roc_auc']].round(5).to_string(index=False))

# 2. Paired exact McNemar test: on a common set of samples
mcnemar_rows=[]
for a,b in combinations(MODELS,2):
    correct_a=model_arrays[a]==labels
    correct_b=model_arrays[b]==labels
    a_only=int((correct_a&~correct_b).sum())
    b_only=int((~correct_a&correct_b).sum())
    both=int((correct_a&correct_b).sum())
    neither=int((~correct_a&~correct_b).sum())
    discordant=a_only+b_only
    pvalue=float(binomtest(min(a_only,b_only),discordant,0.5).pvalue) if discordant else 1.0
    mcnemar_rows.append({'model_a':a,'model_b':b,'both_correct':both,
       'only_a_correct':a_only,'only_b_correct':b_only,'both_wrong':neither,
       'discordant':discordant,'exact_mcnemar_p':pvalue})
mcnemar_df=pd.DataFrame(mcnemar_rows)
csv_out(mcnemar_df,'exact_mcnemar_tests.csv')

# 3. Shared-index paired nonparametric bootstrap over TEST examples
rng=np.random.default_rng(SEED)
boot={m:np.empty(BOOTSTRAP_REPS,dtype=float) for m in MODELS}
# Iterate, keeping indices shared across models, avoiding a large RAM array.
for rep in range(BOOTSTRAP_REPS):
    ii=rng.integers(0,len(labels),size=len(labels))
    yy=labels[ii]
    for m in MODELS:
        boot[m][rep]=f1_score(yy,model_arrays[m][ii],average='macro',labels=[0,1],zero_division=0)
ci_rows=[]
for m in MODELS:
    lo,hi=np.quantile(boot[m],[0.025,0.975])
    ci_rows.append({'model':m,'macro_f1':float(metric_df.set_index('model').loc[m,'macro_f1']),
        'ci95_lower':float(lo),'ci95_upper':float(hi),'bootstrap_repetitions':BOOTSTRAP_REPS})
ci_df=pd.DataFrame(ci_rows)
csv_out(ci_df,'macro_f1_bootstrap_ci.csv')

paired_rows=[]
for a,b in combinations(MODELS,2):
    diff=boot[a]-boot[b]
    lo,hi=np.quantile(diff,[0.025,0.975])
    point=float(metric_df.set_index('model').loc[a,'macro_f1']-metric_df.set_index('model').loc[b,'macro_f1'])
    paired_rows.append({'model_a':a,'model_b':b,'point_macro_f1_difference':point,
        'ci95_lower':float(lo),'ci95_upper':float(hi),
        'ci_excludes_zero':bool(lo>0 or hi<0),'bootstrap_repetitions':BOOTSTRAP_REPS})
paired_df=pd.DataFrame(paired_rows)
csv_out(paired_df,'paired_macro_f1_bootstrap.csv')

# 4. Row-level case classification (no source text needed)
errors=ref[['sample_id','text_hash','y_true']].copy()
for m in MODELS:
    errors[m+'_prediction']=model_arrays[m]
    errors[m+'_score']=score_arrays[m]
    errors[m+'_error']=model_arrays[m]!=labels
errors['number_models_wrong']=sum(errors[m+'_error'].astype(int) for m in MODELS)
errors['all_models_wrong']=errors.number_models_wrong==len(MODELS)
errors['distilbert_only_correct']=(~errors['DistilBERT_error'])&errors['LinearSVM_error']&errors['LogisticRegression_error']
errors['distilbert_only_wrong']=errors['DistilBERT_error']&(~errors['LinearSVM_error'])&(~errors['LogisticRegression_error'])
errors['distilbert_error_type']=np.select(
 [(labels==1)&(model_arrays['DistilBERT']==0),(labels==0)&(model_arrays['DistilBERT']==1)],
 ['false_negative','false_positive'],default='correct')
csv_out(errors,'aligned_error_case_audit.csv')

error_summary=pd.DataFrame([{'category':'all_three_wrong','count':int(errors.all_models_wrong.sum())},
 {'category':'DistilBERT_only_correct','count':int(errors.distilbert_only_correct.sum())},
 {'category':'DistilBERT_only_wrong','count':int(errors.distilbert_only_wrong.sum())},
 {'category':'DistilBERT_false_positive','count':int((errors.distilbert_error_type=='false_positive').sum())},
 {'category':'DistilBERT_false_negative','count':int((errors.distilbert_error_type=='false_negative').sum())}])
csv_out(error_summary,'error_pattern_summary.csv')

# 5. Figures (all saved in both PDF and 300 dpi PNG)
# 1. Macro F1 with paired bootstrap marginal CIs
fig,ax=plt.subplots(figsize=(8,4.8))
plot=ci_df.sort_values('macro_f1')
y=np.arange(len(plot));v=plot.macro_f1.to_numpy()
ax.errorbar(v,y,xerr=[v-plot.ci95_lower.to_numpy(),plot.ci95_upper.to_numpy()-v],fmt='o',capsize=5)
ax.set(yticks=y,yticklabels=plot.model,xlim=(0,1),xlabel='Macro-F1',title='EDOS Test Macro-F1 and 95% Bootstrap CI')
figure('Figure1_MacroF1_CI')

# 2. Confusion matrices
for m in MODELS:
    fig,ax=plt.subplots(figsize=(5.5,4.7))
    ConfusionMatrixDisplay(confusion_matrix(labels,model_arrays[m],labels=[0,1]),display_labels=['Not sexist','Sexist']).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
    ax.set_title(m+' — Test Confusion Matrix')
    figure('Figure2_Confusion_'+m)

# 3. ROC
fig,ax=plt.subplots(figsize=(7,5.5))
for m in MODELS:
    fpr,tpr,_=roc_curve(labels,score_arrays[m]);auc=roc_auc_score(labels,score_arrays[m])
    ax.plot(fpr,tpr,label=f'{m} (AUC {auc:.3f})')
ax.plot([0,1],[0,1],ls='--',c='gray')
ax.set(xlabel='False positive rate',ylabel='True positive rate',title='EDOS ROC Curves');ax.legend()
figure('Figure3_ROC')

# 4. PR (SVM uses decision scores; not calibrated probabilities)
fig,ax=plt.subplots(figsize=(7,5.5))
for m in MODELS:
    p,r,_=precision_recall_curve(labels,score_arrays[m]);ap=average_precision_score(labels,score_arrays[m])
    ax.plot(r,p,label=f'{m} (AP {ap:.3f})')
ax.set(xlabel='Recall',ylabel='Precision',title='EDOS Precision–Recall Curves');ax.legend()
figure('Figure4_PR')

# 5. Class recall
fig,ax=plt.subplots(figsize=(8,5))
recalls=pd.DataFrame(class_rows).pivot(index='model',columns='class',values='recall').loc[MODELS]
recalls.plot(kind='bar',ax=ax);ax.set_ylim(0,1);ax.set_ylabel('Recall');ax.set_title('EDOS Per-Class Recall');ax.tick_params(axis='x',rotation=15)
figure('Figure5_Class_Recall')

# 6. Paired macro F1 differences
fig,ax=plt.subplots(figsize=(8,4.5))
p=paired_df.copy(); names=p.model_a+' − '+p.model_b;y=np.arange(len(p));v=p.point_macro_f1_difference.to_numpy()
ax.errorbar(v,y,xerr=[v-p.ci95_lower.to_numpy(),p.ci95_upper.to_numpy()-v],fmt='o',capsize=5)
ax.axvline(0,ls='--',c='gray');ax.set(yticks=y,yticklabels=names,xlabel='Paired difference in macro-F1',title='Bootstrap 95% CIs for Paired Macro-F1 Differences')
figure('Figure6_Paired_Bootstrap')

# 7. Correctness disagreement patterns
fig,ax=plt.subplots(figsize=(8,4.5))
error_summary.plot(x='category',y='count',kind='bar',ax=ax,legend=False)
ax.set(ylabel='Test records',xlabel='Error pattern',title='Cross-Model Error Analysis');ax.tick_params(axis='x',rotation=28)
figure('Figure7_Error_Patterns')

# 8. Positive-class precision and recall
fig,ax=plt.subplots(figsize=(8,4.8))
metric_df.set_index('model').loc[MODELS][['positive_precision','positive_recall']].plot(kind='bar',ax=ax)
ax.set_ylim(0,1);ax.set(ylabel='Score',xlabel='Model',title='Positive Class — Precision and Recall');ax.tick_params(axis='x',rotation=15)
figure('Figure8_Positive_Precision_Recall')

# 6. Reproducibility, limitations, and reporting
report={
 'project':'QAMIC-Bench','stage':'Step 6 — Statistical Validation and Error Analysis',
 'created_utc':datetime.now(timezone.utc).isoformat(),'test_samples':int(len(labels)),
 'source':'EDOS','modality':'text','class_0':'not sexist','class_1':'sexist',
 'models':MODELS,'model_predictions_aligned':True,'test_predictions_reused_without_retraining':True,
 'test_models_previously_frozen': 'claimed_by_step5_protocol_not_independently_verified_here',
 'bootstrap_seed':SEED,'bootstrap_repetitions':BOOTSTRAP_REPS,
 'mcnemar_test':'two-sided exact binomial on paired correctness discordances',
 'model_metrics':metric_df.to_dict(orient='records'),
 'mcnemar_results':mcnemar_df.to_dict(orient='records'),
 'paired_macro_f1_results':paired_df.to_dict(orient='records'),
 'source_prediction_sha256':file_hashes,
 'near_duplicate_audit':'NOT_PERFORMED',
 'cross_modal_data':'NOT_AVAILABLE_FOR_THIS_EVALUATION',
 'quality_adaptive_superiority':'NOT_ESTABLISHED',
 'test_set_policy':'Do not change models or hyperparameters based on these test outcomes',
 'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}
with open(OUT/'step6_report.json','w',encoding='utf-8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
print('\nEXACT MCNEMAR P VALUES:')
print(mcnemar_df.to_string(index=False))
print('\nPAIRED BOOTSTRAP CIs:')
print(paired_df.round(6).to_string(index=False))
print('\nSTEP 6 COMPLETED — Outputs:',OUT)
print('Please upload: step6_report.json and paired_macro_f1_bootstrap.csv')
