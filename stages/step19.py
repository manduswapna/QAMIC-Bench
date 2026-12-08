"""QAMIC-Bench Step 19 — controlled quality-weighting ablation on Uli Q2.

Same strict+weak training examples in all regimes; no source test access.
Weights: uniform (1), fixed discount for one-vote labels (0.5), and
train-only, shrinkage-based annotator reliability weights.

Set LANGUAGES and SEEDS below to select workload. 3 regimes x 2 languages
x 5 seeds is 30 XLM-R fits and may take substantial GPU time.
Default completes up to three NEW fits per execution; rerun to continue.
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
OUT=ROOT/'outputs'/'step19_multiseed_weighting'
OUT.mkdir(parents=True,exist_ok=True)

# Workload can be enlarged without modifying code internals.
LANGUAGES=('en','ta')
SEEDS=(42,123,456,789,2026)
REGIMES=('uniform','fixed_weak_discount','train_annotator_adaptive')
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
REPORT=OUT/'step19_report.json'
MAX_NEW_RUNS=int(os.environ.get('QAMIC_STEP19_MAX_NEW_RUNS','3'))
KEEP_BEST_MODELS=os.environ.get('QAMIC_STEP19_KEEP_BEST_MODELS','1')=='1'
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

log('STEP 19 — Repeated-seed quality-weighting ablation')
log('Root:',ROOT,'Languages:',LANGUAGES,'Seeds:',SEEDS)
for path in [*FILES.values(),ANNOT,S13/'step13_report.json',S14/'step14_report.json',S15/'step15_report.json',S16/'step16_report.json']:
 must(path.is_file(),f'Missing required file: {path}')
r13=loadj(S13/'step13_report.json');r14=loadj(S14/'step14_report.json')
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

# Language/task-specific annotator reliability, no dev/test labels accessed.
rel=a_eval.groupby(['annotator_id','sample_id'],as_index=False).agrees.max().groupby('annotator_id').agrees.agg(['sum','count']).reset_index()
rel.columns=['annotator_id','agreements','support']
rel['shrunk_reliability']=(rel.agreements+RELIABILITY_PRIOR*RELIABILITY_PRIOR_STRENGTH)/(rel.support+RELIABILITY_PRIOR_STRENGTH)
rel.to_csv(OUT/'training_only_annotator_reliability.csv',index=False)

# Every weak training sample must have a single valid binary annotation
# with a stable annotator identity.
a_weak=a[a.sample_id.isin(F['weak_train'].sample_id)].copy()
counts=a_weak.groupby('sample_id').size()
must(counts.eq(1).all(),'Weak-label annotation file has multiple valid votes for at least one weak training sample')
weak_owner=a_weak[['sample_id','annotator_id','label_num']].copy()
# Unmatched prior-reliability annotators receive the declared shrinkage prior,
# never an artificially perfect reliability score.
weak_owner=weak_owner.merge(rel[['annotator_id','shrunk_reliability','support']],on='annotator_id',how='left',validate='many_to_one')
weak_owner['shrunk_reliability']=weak_owner.shrunk_reliability.fillna(RELIABILITY_PRIOR)
weak_owner['support']=weak_owner.support.fillna(0).astype(int)
weak_owner['adaptive_weight']=weak_owner.shrunk_reliability.clip(0.35,0.95)
weak_owner.to_csv(OUT/'PRIVATE_weak_training_annotator_weights.csv',index=False)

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
          'weight_definition':'strict=1; weak=uniform 1, fixed 0.5, or training-derived shrunk leave-one-out annotator agreement'}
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
  table.to_csv(OUT/'step19_dev_comparison.csv',index=False)
  table.groupby(['language','regime']).dev_macro_f1.agg(['count','mean','std','min','max']).reset_index().to_csv(OUT/'step19_seed_summary.csv',index=False)
  paired=table.pivot_table(index=['language','seed'],columns='regime',values='dev_macro_f1',aggfunc='first')
  paired=paired.reindex(columns=list(REGIMES))
  for name in ('fixed_weak_discount','train_annotator_adaptive'):
   paired[f'{name}_minus_uniform']=paired[name]-paired['uniform']
  paired.reset_index().to_csv(OUT/'step19_paired_seed_differences.csv',index=False)
 savej(REPORT,{'project':'QAMIC-Bench','stage':'Step 19 — Repeated-seed weighting ablation',
               'status':'COMPLETED' if len(results)==TOTAL_RUNS else 'PARTIALLY_COMPLETED',
               'completed_runs':len(results),'planned_runs':TOTAL_RUNS,'results':results,
               'languages':list(LANGUAGES),'seeds':list(SEEDS),'regimes':list(REGIMES),
               'source_test_accessed':False,'source_data':'original Uli training-derived manifests only',
               'label_quality':'provisional single-vote and majority labels, not gold',
               'input_hashes':input_hashes,'protocol_sha256':protocol_hash,
               'limitations':['tiny internal development sets','seed replication is not external validation',
                              'adaptive reliability measures annotator agreement, not ground-truth accuracy']})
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
   if regime=='uniform':train_run['sample_weight']=1.0
   elif regime=='fixed_weak_discount':train_run['sample_weight']=np.where(train_run.is_weak,FIXED_WEAK_WEIGHT,1.0)
   else:train_run['sample_weight']=np.where(train_run.is_weak,train_run.adaptive_weight,1.0)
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
log('STEP 19', 'COMPLETE' if len(all_results)==TOTAL_RUNS else 'PARTIAL',
    'runs finished',len(all_results),'/',TOTAL_RUNS)
log('Upload:',REPORT,'and',OUT/'step19_seed_summary.csv',OUT/'step19_paired_seed_differences.csv')
