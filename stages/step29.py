"""QAMIC-Bench Step 29: reproducible publication-results consolidation.

CPU-only. No model fitting, inference, model/threshold selection or test-data access.
Consolidates previously frozen reports, not raw test samples or predictions.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(os.environ.get('QAMIC_ROOT',r'E:\QAMIC_Bench_Full_Research'))
OUT=ROOT/'outputs'/'step29_publication_results'
FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
S={i:ROOT/'outputs'/folder for i,folder in {
 17:'step17_q2_statistical_validation',18:'step18_quality_weighting_ablation',
 19:'step19_multiseed_weighting',20:'step20_multiseed_statistics',
 21:'step21_quality_weight_diagnostics',22:'step22_question_specific_reliability',
 23:'step23_question_specific_gpu',24:'step24_four_method_statistics',
 25:'step25_evidence_freeze',26:'step26_test_protocol_readiness',
 27:'step27_frozen_original_test_evaluation',
 28:'step28_frozen_test_error_characterization'}.items()}

def check(ok,msg):
 if not bool(ok):raise RuntimeError('STEP29 INTEGRITY FAILURE: '+str(msg))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def load(i,name):
 p=S[i]/name
 check(p.is_file(),f'Missing Step {i} file: {p}')
 return json.loads(p.read_text(encoding='utf-8-sig')) if p.suffix=='.json' else pd.read_csv(p)
def save(df,name):
 p=OUT/name
 df.to_csv(p,index=False,encoding='utf-8');return p

r19=load(19,'step19_report.json')
r20=load(20,'step20_report.json')
r21=load(21,'step21_report.json')
r22=load(22,'step22_report.json')
r23=load(23,'step23_report.json')
r24=load(24,'step24_report.json')
r25=load(25,'step25_report.json')
lock=load(25,'step25_frozen_decision_lock.json')
r26=load(26,'step26_report.json')
protocol=load(26,'step26_frozen_evaluation_protocol.json')
r27=load(27,'step27_report.json')
r28=load(28,'step28_report.json')
stat=load(24,'step24_four_method_seed_summary.csv')
tests=load(24,'step24_twelve_paired_tests.csv')
classes=load(28,'step28_class_metrics_and_recall_ci.csv')
errs=load(28,'step28_error_characterization.csv')

check(r19['status']=='COMPLETED' and r19['completed_runs']==30,'Step 19 incomplete')
check(r23['status']=='COMPLETED' and r23['completed_runs']==10,'Step 23 incomplete')
check(r24['status']=='COMPLETED' and r24['run_records_verified']==40,'Step 24 incomplete')
check(len(tests)==12 and not tests['significant_holm_0_05'].astype(bool).any(),
      'Step 24 test count/significance differs from frozen evidence')
check(r25['evidence_verified'] and r25['selected_primary_model_artifacts_available'],
      'Step25 evidence/model artifacts not verified')
check(r26['status']=='COMPLETED_PROTOCOL_READY' and r26['split_integrity_verified']
      and r26['question_semantics_verified'] and r26['primary_checkpoints_verified'],
      'Step26 protocol was not ready')
check(r27['status']=='COMPLETED' and r27['test_records_evaluated']==2237,'Step27 not complete')
check(r28['status']=='COMPLETED' and r28['n_eligible_total']==2237,'Step28 not complete')
check(r27['no_training_or_test_tuning'] and r28['model_training_performed'] is False
      and r28['threshold_tuning_performed'] is False and r28['new_sample_exclusions']==0,
      'Frozen evaluation was modified')
check(r28['pretest_commitment_sha256']==r27['pretest_commitment_sha256'],
      'Step 27/28 commitment mismatch')
check(r28['source_step26_protocol_sha256']==r26['step26_protocol_sha256']
      ==r27['step26_protocol_sha256'],'Step26/27/28 protocol mismatch')
check(r28['source_step25_decision_lock_sha256']==r25['frozen_decision_lock_sha256'],
      'Frozen decision SHA mismatch')
check(r26['step25_lock_sha256']==r25['frozen_decision_lock_sha256'],
      'Step25/26 decision lock mismatch')
check(r20['source_protocol_sha256']==r19['protocol_sha256'],
      'Step19/20 protocol mismatch')
check(r24['source_protocol_sha256']['step19']==r19['protocol_sha256'] and
      r24['source_protocol_sha256']['step23']==r23['protocol_sha256'],
      'Step24 source protocol mismatch')
check(r25['primary_seed']==42 and lock['selected_primary_seed']==42,
      'Frozen seed has changed')
check(protocol['selected_seed']==42 and protocol['selected_method']=='fixed_weak_discount'
      and protocol['decision_rule'].startswith('argmax logits'),
      'Frozen test method/seed/decision rule mismatch')
check(r27['seed']==42 and r27['frozen_method']=='fixed_weak_discount',
      'Step27 differs from selected method')
check(r28['source_text_loaded'] is False and r28['original_test_annotations_loaded'] is False,
      'Step28 accessed original test records')

expected_methods={'uniform','fixed_weak_discount','train_annotator_adaptive','question_specific_adaptive'}
check(set(stat.regime)==expected_methods and set(stat.language)=={'en','ta'}
      and len(stat)==8 and stat.n_seeds.eq(5).all(),
      'Four-method statistics grid incomplete')
check(len(tests.groupby('language'))==2 and
      set(tests.language)=={'en','ta'} and
      tests.groupby('language').size().eq(6).all(),
      'Pairwise grid incomplete')
check(len(classes)==4 and set(classes.language)=={'en','ta'} and
      set(classes.class_id)=={0,1},'Class-metric grid incomplete')
check(len(errs)==2 and set(errs.language)=={'en','ta'},'Error-summary grid incomplete')

# Verify complete Step24 numeric means from all 40 actual run metadata.
runs=pd.concat([pd.DataFrame(r19['results']),pd.DataFrame(r23['results'])],ignore_index=True)
check(len(runs)==40 and not runs.duplicated(['language','seed','regime']).any(),
      'Duplicate or missing run records')
for row in stat.itertuples(index=False):
 x=runs.loc[(runs.language==row.language)&(runs.regime==row.regime),'dev_macro_f1']
 check(len(x)==5 and np.isclose(x.mean(),row.mean_macro_f1,atol=1e-12)
       and np.isclose(x.std(ddof=1),row.sd_macro_f1,atol=1e-12),
       f'Dev summary differs from run metadata: {row.language}/{row.regime}')

for lang in ('en','ta'):
 chosen=stat[(stat.language==lang)].sort_values('mean_macro_f1',ascending=False).iloc[0]
 check(chosen.regime=='fixed_weak_discount',f'Dev method changed for {lang}')
 check(any(x['language']==lang and x['selected_method']=='fixed_weak_discount'
           for x in lock['selections']),f'Frozen method absent for {lang}')

# Verify Step27 statistics exactly from Step28 frozen error counts; do not open predictions.
result_by_lang={x['language']:x for x in r27['per_language']}
error_by_lang={x['language']:x for x in r28['per_language_errors']}
for lang in ('en','ta'):
 r=result_by_lang[lang];e=error_by_lang[lang]
 tn,fp,fn,tp=(e[k] for k in ('true_negative','false_positive','false_negative','true_positive'))
 n=tn+fp+fn+tp
 p1=tp/(tp+fp) if tp+fp else 0
 rec1=tp/(tp+fn) if tp+fn else 0
 f1=2*p1*rec1/(p1+rec1) if p1+rec1 else 0
 p0=tn/(tn+fn) if tn+fn else 0
 rec0=tn/(tn+fp) if tn+fp else 0
 f0=2*p0*rec0/(p0+rec0) if p0+rec0 else 0
 check(n==r['n_eligible'] and np.isclose((tn+tp)/n,r['accuracy'])
       and np.isclose((f0+f1)/2,r['macro_f1']),
       f'Confusion matrix and Step27 metrics inconsistent for {lang}')
 check(np.isclose(e['macro_f1'],r['macro_f1']) and
       e['n_eligible']==r['n_eligible'],f'Step28 differs from Step27 for {lang}')
 check(r['selected_model_sha256']==protocol['checkpoint_sha256_by_language'][lang],
       f'Test checkpoint SHA differs from freeze for {lang}')

# Exact publication tables from authoritative structured reports.
method_names={
 'uniform':'Uniform',
 'fixed_weak_discount':'Fixed weak-label discount',
 'train_annotator_adaptive':'Pooled annotator-adaptive',
 'question_specific_adaptive':'Question-specific adaptive'
}
development=stat[['language','regime','n_seeds','mean_macro_f1','sd_macro_f1',
                  'min_macro_f1','max_macro_f1']].copy()
development['method_label']=development.regime.map(method_names)
development['evaluation_split']='Strict internal development (NOT original test)'
development=development.sort_values(['language','method_label']).reset_index(drop=True)
save(development,'Table1_Four_Method_Development_Ablation.csv')

pair=tests.copy().sort_values(['language','method_a','method_b']).reset_index(drop=True)
pair['evidence_type']='Exploratory paired-seed dev comparison; 5 seeds, not independent datasets'
save(pair,'Table2_Twelve_Exploratory_Paired_Tests.csv')

test_rows=[]
for lang in ('en','ta'):
 r=result_by_lang[lang]
 test_rows.append({
 'language':lang,'question':'Uli Q2','method':'fixed_weak_discount',
 'seed':42,'eligible_n':r['n_eligible'],
 'positive_proxy_n':r['positive_proxy_reference_count'],
 'negative_proxy_n':r['negative_proxy_reference_count'],
 'accuracy':r['accuracy'],'macro_f1':r['macro_f1'],
 'macro_f1_bootstrap_95_lower':r['bootstrap_macro_f1_95_percentile_ci'][0],
 'macro_f1_bootstrap_95_upper':r['bootstrap_macro_f1_95_percentile_ci'][1],
 'positive_precision':r['positive_precision'],'positive_recall':r['positive_recall'],
 'positive_f1':r['positive_f1'],
 'reference':'Unadjudicated strict multiannotator-majority proxy, not gold',
 'source':'Single frozen Step27 original Uli test evaluation'})
test=pd.DataFrame(test_rows)
save(test,'Table3_Frozen_Held_Out_Test_Performance.csv')
error=errs.copy().sort_values('language').reset_index(drop=True)
save(error,'Table4_Frozen_Test_Error_Analysis.csv')
save(classes.sort_values(['language','class_id']),
     'Table5_Classwise_Reference_Conditional_Metrics.csv')

# Selected seed's internal dev vs one-time test: descriptive only, not a paired comparison.
gap=[]
for lang in ('en','ta'):
 dev=runs[(runs.language==lang)&(runs.regime=='fixed_weak_discount')
          &(runs.seed==42)].iloc[0]
 tst=result_by_lang[lang]
 gap.append({'language':lang,'method':'fixed_weak_discount','seed':42,
             'internal_dev_n':int(dev['dev_samples']),
             'internal_dev_macro_f1':float(dev.dev_macro_f1),
             'heldout_test_n':tst['n_eligible'],'heldout_test_macro_f1':tst['macro_f1'],
             'dev_minus_test_macro_f1':float(dev.dev_macro_f1-tst['macro_f1']),
             'interpretation':'Different subsets; descriptive generalization gap, not paired significance'})
gap_df=pd.DataFrame(gap)
save(gap_df,'Table6_Development_Test_Comparison.csv')

# Publication-quality black/white visualizations, both PNG and PDF.
colors=['#242424','#656565','#989898','#C5C5C5']
for lang in ('en','ta'):
 x=development[development.language.eq(lang)]
 fig,ax=plt.subplots(figsize=(8.5,5))
 pos=np.arange(len(x))
 ax.barh(pos,x.mean_macro_f1,color=colors,xerr=x.sd_macro_f1,capsize=4,
         edgecolor='black',linewidth=.6)
 ax.set_yticks(pos,list(x.method_label))
 ax.set_xlabel('Internal-dev macro-F1 (mean ± SD across 5 seeds)')
 ax.set_xlim(0,1.01)
 ax.set_title(f'{lang.upper()} Q2: four-method development comparison')
 ax.grid(axis='x',alpha=.15)
 fig.tight_layout()
 for ext in ('png','pdf'):
  fig.savefig(FIG/f'Picture_{lang}_Four_Method_Development.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)

fig,ax=plt.subplots(figsize=(7.4,4.8))
y=np.arange(2)
ax.bar(y-.18,test.accuracy,width=.36,color='#777777',label='Accuracy',edgecolor='black')
ax.bar(y+.18,test.macro_f1,width=.36,color='#D0D0D0',label='Macro-F1',edgecolor='black')
ax.set_xticks(y,['English Q2','Tamil Q2']);ax.set_ylim(0,1)
ax.set_ylabel('Frozen original-test score');ax.legend()
ax.set_title('One-time held-out performance of selected seed-42 checkpoints')
fig.tight_layout()
for ext in ('png','pdf'):
 fig.savefig(FIG/f'Picture_Frozen_Test_Performance.{ext}',dpi=300)
plt.close(fig)

fig,ax=plt.subplots(figsize=(7.4,4.8))
ax.bar(y-.18,error.false_negative_rate,width=.36,color='#777777',label='False-negative rate',edgecolor='black')
ax.bar(y+.18,error.false_positive_rate,width=.36,color='#D0D0D0',label='False-positive rate',edgecolor='black')
ax.set_xticks(y,['English Q2','Tamil Q2']);ax.set_ylim(0,1)
ax.set_ylabel('Conditional error rate');ax.legend()
ax.set_title('Frozen model errors relative to provisional majority references')
fig.tight_layout()
for ext in ('png','pdf'):
 fig.savefig(FIG/f'Picture_Frozen_Error_Rates.{ext}',dpi=300)
plt.close(fig)

for lang in ('en','ta'):
 e=error[error.language.eq(lang)].iloc[0]
 cm=np.array([[e.true_negative,e.false_positive],[e.false_negative,e.true_positive]],dtype=int)
 fig,ax=plt.subplots(figsize=(5.2,4.4))
 ax.imshow(cm,cmap='Greys',vmin=0,vmax=max(800,int(cm.max())))
 for (i,j),v in np.ndenumerate(cm):
  ax.text(j,i,f'{v:,}',ha='center',va='center',fontsize=14,
          color='white' if v>380 else 'black')
 ax.set_xticks([0,1],['Negative','Positive']);ax.set_yticks([0,1],['Negative','Positive'])
 ax.set_xlabel('Predicted class');ax.set_ylabel('Proxy reference class')
 ax.set_title(f'{lang.upper()} Q2: frozen original-test confusion matrix')
 fig.tight_layout()
 for ext in ('png','pdf'):
  fig.savefig(FIG/f'Picture_{lang}_Confusion_Matrix.{ext}',dpi=300)
 plt.close(fig)

# Explicitly distinguish the independent test from repeated development work.
md=[
 '# QAMIC-Bench: Consolidated Research Results (through Step 28)',
 '',
 '**Status:** Evidence consolidation completed; no additional experiments.',
 '',
 '## Task definitions',
 '',
 'Uli Question 2 evaluates gendered abuse **directed at a person of marginalized gender or sexuality**. '
 'It is not the same construct as the EDOS sexism benchmark. English and Tamil models were trained and evaluated separately.',
 '',
 '## Development evidence: 40 XLM-RoBERTa runs',
 '',
 'The four training-weighting schemes were compared using five fixed seeds in each language '
 'on the same original-training-derived records; checkpoints were selected on small strict internal-development sets.',
 '',
 '| Language | Weighting scheme | Mean internal-dev macro-F1 ± seed SD |',
 '|---|---|---:|'
]
for row in development.itertuples(index=False):
 md.append(f'| {row.language.upper()} Q2 | {row.method_label} | {row.mean_macro_f1:.4f} ± {row.sd_macro_f1:.4f} |')
md +=['',
 'All 12 exact matched-seed sign-flip pairwise comparisons were nonsignificant after Holm correction. '
 'The best mean development result (fixed discount) is **not** proven superior. '
 'Question-specific adaptive weighting was worse than all baselines across all five English seeds.',
 '',
 '## One-time frozen original-test results',
 '',
 '| Language | Eligible n | Accuracy | Macro-F1 (95% sample bootstrap CI) | Positive recall |',
 '|---|---:|---:|---:|---:|']
for row in test.itertuples(index=False):
 md.append(f'| {row.language.upper()} Q2 | {row.eligible_n:,} | {row.accuracy:.4f} | '
           f'{row.macro_f1:.4f} [{row.macro_f1_bootstrap_95_lower:.4f}, '
           f'{row.macro_f1_bootstrap_95_upper:.4f}] | {row.positive_recall:.4f} |')
md+=['',
 'The fixed method and seed 42 were selected before original-test inference; the prediction rule was argmax logits. '
 'Eligible records were frozen in Step 26 (English 1,103; Tamil 1,134). '
 'The reference is an **unadjudicated multiannotator majority**, not independently verified gold.',
 '',
 '## Frozen error analysis',
 '',
 '| Language | True negative | False positive | False negative | True positive | False-negative rate |',
 '|---|---:|---:|---:|---:|---:|']
for row in error.itertuples(index=False):
 md.append(f'| {row.language.upper()} Q2 | {row.true_negative} | {row.false_positive} | '
           f'{row.false_negative} | {row.true_positive} | {row.false_negative_rate:.4f} |')
md+=['',
 '## Interpretation and mandatory limitations',
 '',
 '- English positive recall of 0.4781 is a substantial limitation: 203 of 389 positive proxy-reference examples were missed.',
 '- The two language results are not controlled cross-lingual transfer, and do not represent a multimodal evaluation.',
 '- The single-annotator weak labels used in training and the majority labels used for testing are not adjudicated gold.',
 '- Seed-level development comparisons are exploratory, because the same small development sets were repeatedly examined.',
 '- Sample bootstrap confidence intervals condition on the selected fixed model and cannot quantify seed variability.',
 '- No test-driven threshold changes, additional model selection, retraining, or sample exclusion are justified after Step 27.',
 '- Hindi Q2, cross-language transfer, multimodal evaluation, and actual Step 8 independent human review remain uncompleted.',
 '- The older Step 15 approval-gated report is obsolete; the later verified Step 17 replays supply the development comparison evidence. It is not an authorization requirement.',
 '',
 '## Future work (not completed results)',
 '',
 'A distinct preregistered evaluation should address multilingual transfer and independent annotation when feasible. '
 'Do not present these proposed analyses as completed findings.'
]
(OUT/'Step29_Paper_Ready_Results.md').write_text('\n'.join(md)+'\n',encoding='utf-8')

inputs={}
for i,names in {
 19:['step19_report.json'],20:['step20_report.json'],21:['step21_report.json'],
 22:['step22_report.json'],23:['step23_report.json'],
 24:['step24_report.json','step24_four_method_seed_summary.csv','step24_twelve_paired_tests.csv'],
 25:['step25_report.json','step25_frozen_decision_lock.json'],
 26:['step26_report.json','step26_frozen_evaluation_protocol.json'],
 27:['step27_report.json'],
 28:['step28_report.json','step28_error_characterization.csv','step28_class_metrics_and_recall_ci.csv']
}.items():
 for name in names:inputs[f'step{i}/{name}']=sha(S[i]/name)
report={'project':'QAMIC-Bench','stage':'Step29 publication evidence consolidation',
 'status':'COMPLETED','created_utc':datetime.now(timezone.utc).isoformat(),
 'inputs_sha256':inputs,'verified_development_runs':40,
 'paired_development_comparisons':12,'all_holm_significant':False,
 'selected_method':'fixed_weak_discount','seed':42,
 'frozen_original_test_records':2237,
 'per_language_test_metrics':test.to_dict('records'),
 'frozen_test_errors':error.to_dict('records'),
 'raw_test_records_opened':False,'test_predictions_opened':False,
 'model_training':False,'model_inference':False,'test_time_tuning':False,
 'independent_human_adjudication':False,'cross_language_transfer':False,
 'multimodal_evaluation':False,
 'conclusion':'Fixed discount was the strongest mean development candidate; none of 12 paired seed tests Holm-significant. English positive recall remains limited.',
 'limitations':['Uli Q2 not identical to EDOS sexism',
                'unadjudicated proxy references',
                'no new independent evaluation',
                'development repeated-use and small sample limitations']}
(OUT/'step29_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
# Zip only outputs generated here, with no original harmful text or user data.
archive=OUT/'Step29_Publication_Results_Package.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in sorted(OUT.rglob('*')):
  if p.is_file() and p!=archive:z.write(p,arcname=p.relative_to(OUT))
print('STEP 29 COMPLETED')
print('Results folder:',OUT)
print(test[['language','eligible_n','accuracy','macro_f1','positive_recall']].to_string(index=False))
print('Zip:',archive)
