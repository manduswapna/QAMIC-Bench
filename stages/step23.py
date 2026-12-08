"""QAMIC-Bench Step 23 — 10-run question-specific reliability validation.

Uses Step 19's frozen XLM-R Base training configuration and training/dev
manifest inputs. Only the annotation weighting policy changes: annotator
reliability is estimated within language + question rather than pooled
across questions. Five predefined seeds for English Q2 and Tamil Q2.
Development-only exploratory comparison, no original Uli test evaluation.
One to three GPU fits per execution; restart this script to resume.
"""
from __future__ import annotations
import os, sys, json, hashlib, random, math, gc
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(os.environ.get('QAMIC_ROOT',r'E:\QAMIC_Bench_Full_Research'))
S13=ROOT/'outputs'/'step13_weak_label_feasibility'
S14=ROOT/'outputs'/'step14_multilingual_gpu_readiness'
S15=ROOT/'outputs'/'step15_xlmr_en_q2'
S16=ROOT/'outputs'/'step16_xlmr_ta_q2'
S19=ROOT/'outputs'/'step19_multiseed_weighting'
S22=ROOT/'outputs'/'step22_question_specific_reliability'
OUT=ROOT/'outputs'/'step23_question_specific_gpu'
OUT.mkdir(parents=True,exist_ok=True)

# Workload can be enlarged without modifying code internals.
LANGUAGES=('en','ta')
SEEDS=(42,123,456,789,2026)
REGIMES=('question_specific_adaptive',)
MODEL='xlm-roberta-base'
EPOCHS=3
MAX_LENGTH=128
BATCH_SIZE=2
ACCUM=8
LR=2e-5
WD=0.01
FIXED_WEAK_WEIGHT=0.5
RELIABILITY_PRIOR=0.65
RELIABILITY_PRIOR_STRENGTH=20
RELIABILITY_MIN_SUPPORT=1
REPORT=OUT/'step23_report.json'
MAX_NEW_RUNS=int(os.environ.get('QAMIC_STEP23_MAX_NEW_RUNS','3'))
KEEP_BEST_MODELS=os.environ.get('QAMIC_STEP23_KEEP_BEST_MODELS','1')=='1'
assert MAX_NEW_RUNS>=1

FILES={
 'strict_train':S13/'CANDIDATE_strict_internal_train.csv',
 'weak_train':S13/'CANDIDATE_weak_train_only.csv',
 'strict_dev':S13/'CANDIDATE_strict_internal_dev.csv'
}
ANNOT=ROOT/'data'/'processed'/'qamic_individual_annotations.csv'

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def loadj(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def savej(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');q.replace(p)
def must(flag,why):
 if not flag:raise RuntimeError(why)

def log(*a):print(*a,flush=True)

log('STEP 23 — Frozen-protocol question-specific weighting evaluation')
log('Root:',ROOT,'Languages:',LANGUAGES,'Seeds:',SEEDS)
for path in [*FILES.values(),ANNOT,S13/'step13_report.json',S14/'step14_report.json',S15/'step15_report.json',S16/'step16_report.json']:
 must(path.is_file(),f'Missing required file: {path}')
r13=loadj(S13/'step13_report.json');r14=loadj(S14/'step14_report.json')
for path in [S19/'step19_report.json',S22/'step22_report.json']:
 must(path.is_file(),f'Missing prerequisite: {path}')
old19=loadj(S19/'step19_report.json');old22=loadj(S22/'step22_report.json')
must(old19.get('status')=='COMPLETED' and old19.get('completed_runs')==30,'Step 19 not complete')
must(old22.get('status')=='COMPLETED' and old22.get('models_trained')==0,'Step 22 audit not complete')
must(old22.get('original_uli_test_accessed') is False,'Step 22 protocol access check failed')
must(old22.get('source_protocol_sha256')==old19.get('protocol_sha256'),'Step 19/22 protocol mismatch')
for key,path in [('strict_train',FILES['strict_train']),('weak_train',FILES['weak_train']),('annotations',ANNOT)]:
 must(sha(path)==old22['input_sha256'][key],f'Step 22 source hash mismatch {key}')

must(r13.get('global_train_dev_hash_overlap')==0,'Step 13 train-dev hash audit failed')
must(r14.get('train_dev_exact_hash_overlap')==0,'Step 14 train-dev hash audit failed')
for key,path in FILES.items():
 must(sha(path)==r14['input_sha256'].get(path.name),f'Manifests changed since Step 14: {path}')
for lang,folder in [('en',S15),('ta',S16)]:
 report=loadj(folder/('step15_report.json' if lang=='en' else 'step16_report.json'))
 must(report['status']=='COMPLETED' and not report['original_test_accessed'],f'Prior {lang} experiment incomplete or test accessed')
 must(report['manifest_sha256']['strict_dev']==sha(FILES['strict_dev']),f'{lang} dev manifest differs from prior run')

cols={'sample_id','text','language','question','source_split','diagnostic_target','binary_votes','normalized_text_sha256','label_provenance'}
F={k:pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig') for k,p in FILES.items()}
for name,frame in F.items():
 must(cols.issubset(frame.columns),f'{name} lacks {sorted(cols-set(frame.columns))}')
 must(frame.source_split.eq('train').all(),f'{name} contains original test samples')
 must(frame.diagnostic_target.isin(['0','1']).all(),f'{name} contains nonbinary target')
 must(frame.sample_id.is_unique,f'{name} contains duplicate sample IDs')
 exp=('SINGLE_ANNOTATOR_WEAK' if name=='weak_train' else 'MULTIANNOTATOR_MAJORITY_NOT_GOLD')
 must(frame.label_provenance.eq(exp).all(),f'Incorrect provenance in {name}')
 must((pd.to_numeric(frame.binary_votes).eq(1) if name=='weak_train' else pd.to_numeric(frame.binary_votes).ge(2)).all(),f'Vote-count mismatch in {name}')

# All reliability evidence is computed on TRAINING examples only. Test and
# internal-development annotations are never read for reliability estimation.
a=pd.read_csv(ANNOT,dtype=str,keep_default_na=False,encoding='utf-8-sig',low_memory=False)
for col in ('sample_id','annotator_id','binary_label','source'):
 must(col in a.columns,f'Annotation source lacks {col}')
a=a[a.source.str.upper().eq('ULI')].copy()
a['label_num']=pd.to_numeric(a.binary_label,errors='coerce')
a=a[a.label_num.isin([0,1])].copy()
a['label_num']=a.label_num.astype(int)
# A label's reliability is based on agreement with the majority of OTHER
# annotators on a training-only multi-annotated item; any ties are omitted.
strict_training_ids=set(F['strict_train'].sample_id)
a_train=a[a.sample_id.isin(strict_training_ids)].copy()
must(not a_train.duplicated(['sample_id','annotator_id']).any(),'Duplicate annotator votes on training examples')

# Compare each annotation with leave-one-annotator-out strict majority.
ref=a_train.groupby('sample_id').label_num.agg(['sum','count']).reset_index()
a_train=a_train.merge(ref,on='sample_id',how='left',validate='many_to_one')
a_train['other_sum']=a_train['sum']-a_train['label_num']
a_train['other_count']=a_train['count']-1
a_train['other_majority']=np.where(
 a_train['other_count']>=1,
 np.where(2*a_train['other_sum']>a_train['other_count'],1,
          np.where(2*a_train['other_sum']<a_train['other_count'],0,np.nan)),np.nan)
a_eval=a_train[a_train.other_majority.notna()].copy()
a_eval['agrees']=(a_eval.label_num==a_eval.other_majority).astype(int)

# Step 22 validated that raw annotation task strings are represented as
# question_1/question_2/question_3. Use the locked training manifest to
# assign question and language. Matching occurs only by sample_id.
train_manifest=pd.concat([F['strict_train'][['sample_id','language','question']],
                          F['weak_train'][['sample_id','language','question']]],ignore_index=True)
must(train_manifest.sample_id.is_unique,'Training manifest sample IDs not unique')
# Only original-training-derived annotation IDs are retained. No original
# test-split annotation is used in reliability estimation or model selection.
training_ids=set(train_manifest.sample_id)
a=a[a.sample_id.isin(training_ids)].copy()
must(len(a)>0,'No original-training-derived annotation rows found')
if {'language','question'}.issubset(a.columns):
 # Raw strings may encode `question_2` while manifest says `q2`.
 a=a.drop(columns=['language','question'])
a=a.merge(train_manifest,on='sample_id',how='left',validate='many_to_one')
must(a.language.notna().all() and a.question.notna().all(),'Training annotator IDs not mapped to manifest')
# a_eval was constructed using only strict training IDs. Restore the
# validated task-specific metadata before estimating question-specific rates.
a_eval=a_eval.drop(columns=['language','question'],errors='ignore')
a_eval=a_eval.merge(train_manifest,on='sample_id',how='left',validate='many_to_one')
must(a_eval.language.notna().all(),'Strict training annotations missing task metadata')
rel=(a_eval.groupby(['language','question','annotator_id','sample_id'],as_index=False)
      .agg(agrees=('agrees','max'))
      .groupby(['language','question','annotator_id'],as_index=False)
      .agg(agreements=('agrees','sum'),support=('agrees','size')))
rel['shrunk_reliability']=(rel.agreements+RELIABILITY_PRIOR*RELIABILITY_PRIOR_STRENGTH)/(rel.support+RELIABILITY_PRIOR_STRENGTH)
rel.to_csv(OUT/'training_only_q2_specific_annotator_reliability.csv',index=False)

# A weak training sample has exactly one valid binary vote.
a_weak=a[a.sample_id.isin(F['weak_train'].sample_id)].copy()
counts=a_weak.groupby('sample_id').size()
must(set(counts.index)==set(F['weak_train'].sample_id) and counts.eq(1).all(),
     'Weak training samples lack exactly one binary annotator vote')
weak_owner=a_weak[['sample_id','language','question','annotator_id','label_num']].copy()
weak_owner=weak_owner.merge(rel[['language','question','annotator_id','shrunk_reliability','support']],
                            on=['language','question','annotator_id'],how='left',validate='many_to_one')
weak_owner['shrunk_reliability']=weak_owner.shrunk_reliability.fillna(RELIABILITY_PRIOR)
weak_owner['support']=weak_owner.support.fillna(0).astype(int)
weak_owner['adaptive_weight']=weak_owner.shrunk_reliability.clip(0.35,0.95)
weak_owner.to_csv(OUT/'PRIVATE_training_only_q2_specific_weights.csv',index=False)

# Locked Step 22 CPU diagnostics are a scientific consistency oracle.
for lang in LANGUAGES:
 z=weak_owner[(weak_owner.language==lang)&(weak_owner.question=='q2')]
 historical=next(x for x in old22['comparison'] if x['language']==lang)
 expected=next(x for x in old22['diagnostic_summary'] if x['language']==lang and x['scheme']=='qspec' and x['diagnostic_cap']==0.95)
 must(len(z)==historical['weak_examples'],f'{lang} weak rows disagree with Step 22')
 must(abs(z.adaptive_weight.mean()-expected['mean_weight'])<1e-12,
      f'{lang} new mean reliability weight differs from frozen Step 22')
 must(z.adaptive_weight.round(6).nunique()==expected['distinct_weights_6dp'],
      f'{lang} distinct weights differ from Step 22')
 must(int(np.isclose(z.adaptive_weight,0.95).sum())==expected['at_cap_count'],
      f'{lang} cap count differs from Step 22')
log('Question-specific training weights independently replayed Step 22 for English/Tamil Q2.')

for lang in LANGUAGES:
 must(lang in ('en','ta'),f'Unsupported language {lang}; Hindi strict dev remains too small')
for seed in SEEDS:must(isinstance(seed,int),f'Non-integer seed {seed}')

import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
must(torch.cuda.is_available(),'CUDA unavailable: use the qamic_full GPU kernel')
DEVICE=torch.device('cuda:0'); log('CUDA:',torch.cuda.get_device_name(0),torch.__version__)
TOKENIZER=AutoTokenizer.from_pretrained(MODEL,use_fast=True)

class WeightedText(Dataset):
 def __init__(self,df):self.df=df.reset_index(drop=True)
 def __len__(self):return len(self.df)
 def __getitem__(self,index):
  row=self.df.iloc[index]
  enc=TOKENIZER(str(row.text),max_length=MAX_LENGTH,truncation=True,padding='max_length',return_tensors='pt')
  return {**{k:v.squeeze(0) for k,v in enc.items()},
          'labels':torch.tensor(int(row.diagnostic_target)),
          'sample_weight':torch.tensor(float(row.sample_weight),dtype=torch.float32)}

def dataloader(df,shuffle,seed):
 generator=torch.Generator();generator.manual_seed(seed)
 return DataLoader(WeightedText(df),batch_size=BATCH_SIZE,shuffle=shuffle,
                   num_workers=0,pin_memory=True,generator=generator)

def evaluate(model,loader):
 model.eval();truth=[];pred=[]
 with torch.no_grad():
  for batch in loader:
   truth+=batch.pop('labels').tolist();batch.pop('sample_weight')
   inp={k:v.to(DEVICE,non_blocking=True) for k,v in batch.items()}
   with torch.autocast(device_type='cuda',dtype=torch.float16):
    logits=model(**inp).logits
   pred+=logits.argmax(-1).cpu().tolist()
 return {'n':len(truth),'macro_f1':float(f1_score(truth,pred,average='macro',zero_division=0)),
         'accuracy':float(accuracy_score(truth,pred)),
         'positive_f1':float(f1_score(truth,pred,pos_label=1,zero_division=0)),
         'confusion_matrix':confusion_matrix(truth,pred,labels=[0,1]).tolist()}

input_hashes={k:sha(v) for k,v in FILES.items()}
input_hashes['annotations']=sha(ANNOT)
protocol={'model':MODEL,'epochs':EPOCHS,'max_length':MAX_LENGTH,'batch':BATCH_SIZE,'accum':ACCUM,'lr':LR,'wd':WD,
          'fixed_weak_weight':FIXED_WEAK_WEIGHT,'reliability_prior':RELIABILITY_PRIOR,
          'reliability_prior_strength':RELIABILITY_PRIOR_STRENGTH,'seed_list':list(SEEDS),
          'language_list':list(LANGUAGES),'regimes':list(REGIMES),'source_hashes':input_hashes,
          'no_original_test_access':True,'strict_dev_not_gold':True,
          'weight_definition':'strict=1; weak=question-specific (language/question/annotator) shrunk leave-one-out agreement clipped [0.35,0.95]'
          ,'comparison_protocol_sha256':old19['protocol_sha256'],'step22_source_sha256':sha(S22/'step22_report.json')}
lock=OUT/'experiment_lock.json'
if lock.is_file():must(loadj(lock)==protocol,'Experiment configuration changed; use a new output folder or restore previous configuration')
else:savej(lock,protocol)

# Resume runs from their individually committed records, not a partial shared report.
protocol_hash=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
all_results=[]
for f in sorted(OUT.glob('*/seed_*/*/run_result.json')):
 r=loadj(f)
 must(r.get('run_protocol_hash')==protocol_hash,f'Protocol mismatch in {f}')
 must(r['language'] in LANGUAGES and r['seed'] in SEEDS and r['regime'] in REGIMES,f'Unexpected run identity: {f}')
 all_results.append(r)
keys=[(r['language'],r['seed'],r['regime']) for r in all_results]
must(len(set(keys))==len(keys),'Duplicate run identities')
TOTAL_RUNS=len(LANGUAGES)*len(SEEDS)*len(REGIMES)
new_runs=0

def publish_progress():
 results=sorted(all_results,key=lambda r:(r['language'],r['seed'],REGIMES.index(r['regime'])))
 if results:
  table=pd.DataFrame(results)
  table.to_csv(OUT/'step23_dev_comparison.csv',index=False)
  table.groupby(['language','regime']).dev_macro_f1.agg(['count','mean','std','min','max']).reset_index().to_csv(OUT/'step23_seed_summary.csv',index=False)
  paired=table.pivot_table(index=['language','seed'],columns='regime',values='dev_macro_f1',aggfunc='first')
  paired.reset_index().to_csv(OUT/'step23_paired_seed_differences.csv',index=False)
 savej(REPORT,{'project':'QAMIC-Bench','stage':'Step 23 — Question-specific adaptive weighting GPU validation',
               'status':'COMPLETED' if len(results)==TOTAL_RUNS else 'PARTIALLY_COMPLETED',
               'completed_runs':len(results),'planned_runs':TOTAL_RUNS,'results':results,
               'languages':list(LANGUAGES),'seeds':list(SEEDS),'regimes':list(REGIMES),
               'source_test_accessed':False,'source_data':'original Uli training-derived manifests only',
               'label_quality':'provisional single-vote and majority labels, not gold',
               'input_hashes':input_hashes,'protocol_sha256':protocol_hash,
               'prior_step19_sha256':sha(S19/'step19_report.json'),'prior_step22_sha256':sha(S22/'step22_report.json'),
               'limitations':['Development-only comparison; no independent test assessment',
                              'Five seeds are not independent datasets',
                              'Annotator agreement is not adjudicated annotation accuracy']})
publish_progress()
for lang in LANGUAGES:
 strict=F['strict_train'].query('language==@lang and question=="q2"').copy()
 weak=F['weak_train'].query('language==@lang and question=="q2"').copy()
 dev=F['strict_dev'].query('language==@lang and question=="q2"').copy()
 must(len(strict)>0 and len(weak)>0 and len(dev)>0,f'{lang}: Missing task samples')
 must(dev.diagnostic_target.value_counts().reindex(['0','1'],fill_value=0).min()>=5,'Insufficient development class support')
 train=pd.concat([strict.assign(is_weak=False),weak.assign(is_weak=True)],ignore_index=True)
 must(not train.sample_id.duplicated().any(),f'{lang}: Training IDs duplicated')
 must(not (set(train.normalized_text_sha256)&set(dev.normalized_text_sha256)),f'{lang}: Train/dev text-hash leakage')
 train=train.merge(weak_owner[['sample_id','adaptive_weight']],on='sample_id',how='left',validate='one_to_one')
 must(train.loc[train.is_weak,'adaptive_weight'].notna().all(),f'{lang}: Unmatched single-vote annotator')
 must(train.loc[train.is_weak].diagnostic_target.astype(int).eq(train.loc[train.is_weak].sample_id.map(weak_owner.set_index('sample_id').label_num)).all(),f'{lang}: Weak label disagrees with annotation source')
 dev=dev.sort_values('sample_id').reset_index(drop=True).assign(sample_weight=1.0)
 for seed in SEEDS:
  for regime in REGIMES:
   work=OUT/lang/f'seed_{seed}'/regime
   result_path=work/'run_result.json'
   if result_path.is_file():
    log('SKIP completed',lang,seed,regime)
    continue
   if new_runs>=MAX_NEW_RUNS:
    log('Reached run budget. Rerun notebook for next pending runs.')
    break
   log(f'\n=== {lang}/q2 seed {seed} regime {regime} ===')
   work.mkdir(parents=True,exist_ok=True)
   train_run=train.copy()
   train_run['sample_weight']=np.where(train_run.is_weak,train_run.adaptive_weight,1.0)
   must((train_run.sample_weight>0).all(),'Zero or missing sample weight')
   checkpoint=work/'last_checkpoint.pt';best_dir=work/'best_model'
   ckpath=work/'best_dev_metrics.json'
   torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
   model=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2).to(DEVICE)
   optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
   steps=EPOCHS*math.ceil(math.ceil(len(train_run)/BATCH_SIZE)/ACCUM)
   scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=max(1,int(steps*0.06)),num_training_steps=steps)
   scaler=torch.amp.GradScaler('cuda',enabled=True)
   history=[];begin=1;best=-1;best_epoch=0
   if checkpoint.is_file():
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    must(ck['protocol']==protocol and ck['lang']==lang and ck['regime']==regime and ck['seed']==seed,'Resume checkpoint configuration mismatch')
    model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
    history=ck['history'];begin=ck['epoch']+1;best=ck['best'];best_epoch=ck['best_epoch']
    torch.set_rng_state(ck['rng_torch']);np.random.set_state(ck['rng_numpy']);random.setstate(ck['rng_python']);torch.cuda.set_rng_state_all(ck['rng_cuda'])
    log('Resumed after epoch',ck['epoch'])
   train_loader=dataloader(train_run,True,seed)
   dev_loader=dataloader(dev,False,seed)
   for epoch in range(begin,EPOCHS+1):
    # Generator reset per epoch ensures full-epoch resume produces the same shuffle.
    train_loader.generator.manual_seed(seed+epoch*10007)
    model.train();optimizer.zero_grad(set_to_none=True)
    running=0.0
    for index,batch in enumerate(train_loader):
     target=batch.pop('labels').to(DEVICE,non_blocking=True)
     weights=batch.pop('sample_weight').to(DEVICE,non_blocking=True)
     inputs={k:v.to(DEVICE,non_blocking=True) for k,v in batch.items()}
     with torch.autocast(device_type='cuda',dtype=torch.float16):
      logits=model(**inputs).logits
      ce=torch.nn.functional.cross_entropy(logits.float(),target,reduction='none')
      loss=(ce*weights).sum()/weights.sum().clamp_min(1e-8)
     scaler.scale(loss/ACCUM).backward();running+=float(loss.detach().cpu())
     if (index+1)%ACCUM==0 or (index+1)==len(train_loader):
      scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
      scaler.step(optimizer);scaler.update();scheduler.step();optimizer.zero_grad(set_to_none=True)
     if (index+1)%300==0:log(f'{lang} {regime} epoch {epoch} batch {index+1}/{len(train_loader)}')
    dev_metrics=evaluate(model,dev_loader)
    entry={'epoch':epoch,'train_mean_loss':running/len(train_loader),**{f'dev_{k}':v for k,v in dev_metrics.items() if k!='confusion_matrix'}}
    history.append(entry)
    if dev_metrics['macro_f1']>best:
     best=dev_metrics['macro_f1'];best_epoch=epoch
     model.save_pretrained(best_dir,safe_serialization=True);TOKENIZER.save_pretrained(best_dir)
     savej(ckpath,{'lang':lang,'regime':regime,'seed':seed,'epoch':epoch,**dev_metrics})
    ck={'protocol':protocol,'lang':lang,'regime':regime,'seed':seed,'epoch':epoch,'model':model.state_dict(),
        'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
        'history':history,'best':best,'best_epoch':best_epoch,'rng_torch':torch.get_rng_state(),
        'rng_numpy':np.random.get_state(),'rng_python':random.getstate(),'rng_cuda':torch.cuda.get_rng_state_all()}
    tmp=work/'last_checkpoint.tmp';torch.save(ck,tmp);tmp.replace(checkpoint)
    pd.DataFrame(history).to_csv(work/'training_history.csv',index=False)
    log(lang,regime,seed,'epoch',epoch,'dev macro-F1',round(dev_metrics['macro_f1'],4))
   must(ckpath.is_file(),'Best checkpoint was not produced')
   m=loadj(ckpath)
   run_result={'language':lang,'question':'q2','seed':seed,'regime':regime,
               'train_samples':len(train_run),'strict_train':len(strict),'weak_train':len(weak),'dev_samples':len(dev),
               'best_epoch':m['epoch'],'dev_macro_f1':m['macro_f1'],'dev_accuracy':m['accuracy'],
               'dev_positive_f1':m['positive_f1'],
               'weak_weight_mean':float(train_run.loc[train_run.is_weak,'sample_weight'].mean()),
               'run_protocol_hash':protocol_hash}
   savej(result_path,run_result)
   all_results.append(run_result)
   new_runs+=1
   if checkpoint.is_file():checkpoint.unlink()  # final epoch optimizer state is bulky
   if not KEEP_BEST_MODELS and best_dir.is_dir():
    import shutil
    shutil.rmtree(best_dir)
   publish_progress()
   log('Completed',len(all_results),'of',TOTAL_RUNS,'planned fits')
   del model,optimizer,scheduler,scaler;gc.collect();torch.cuda.empty_cache()

publish_progress()
log('STEP 23', 'COMPLETE' if len(all_results)==TOTAL_RUNS else 'PARTIAL',
    'runs finished',len(all_results),'/',TOTAL_RUNS)
log('Upload:',REPORT,'and',OUT/'step23_seed_summary.csv',OUT/'step23_paired_seed_differences.csv')

if len(all_results)==TOTAL_RUNS:
 baseline=pd.DataFrame(old19['results'])
 new=pd.DataFrame(all_results)
 records=[]
 for lang in LANGUAGES:
  aa=new[new.language.eq(lang)].set_index('seed').dev_macro_f1
  for regime in ('uniform','fixed_weak_discount','train_annotator_adaptive'):
   bb=baseline[(baseline.language==lang)&(baseline.regime==regime)].set_index('seed').dev_macro_f1
   must(set(aa.index)==set(bb.index)==set(SEEDS),'Missing matched seeds')
   dif=(aa-bb).sort_index()
   records.append({'language':lang,'new_method':'question_specific_adaptive','baseline':regime,
                   'matched_seeds':len(dif),'new_mean_macro_f1':float(aa.mean()),
                   'baseline_mean_macro_f1':float(bb.mean()),
                   'mean_paired_dev_macro_f1_difference':float(dif.mean()),
                   'sd_seed_difference':float(dif.std(ddof=1)),
                   'positive_seed_differences':int((dif>0).sum()),
                   'negative_seed_differences':int((dif<0).sum()),
                   'ties':int((dif==0).sum())})
 pd.DataFrame(records).to_csv(OUT/'step23_vs_step19_seed_matched_comparison.csv',index=False)
 log('Step 23 finished: descriptive comparisons saved; formal inference is subsequent Step 24.')
