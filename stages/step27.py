# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 27 — one-time frozen Uli Q2 held-out evaluation.

The first invocation commits an immutable evaluation input/protocol ledger BEFORE
reading held-out texts or labels. Existing completed per-language evaluations are
verified and skipped, not recomputed. Incomplete languages can be resumed with
THE SAME frozen checkpoint/protocol. Never tune using these test outcomes.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, tempfile, gc
import numpy as np
import pandas as pd

ROOT=Path(os.environ.get('QAMIC_ROOT',r'E:\QAMIC_Bench_Full_Research'))
S13=ROOT/'outputs'/'step13_weak_label_feasibility'
S25=ROOT/'outputs'/'step25_evidence_freeze'
S26=ROOT/'outputs'/'step26_test_protocol_readiness'
DATA=ROOT/'data'/'processed'
OUT=ROOT/'outputs'/'step27_frozen_original_test_evaluation'
OUT.mkdir(parents=True,exist_ok=True)
LANGS=('en','ta')
COUNTS={'en':1103,'ta':1134}
MODEL_BATCH=16
MAX_LEN=128   # locked Step 19 training token limit
BOOTSTRAP_REPS=5000
BOOTSTRAP_SEED=270027

P={
 'freeze':S25/'step25_frozen_decision_lock.json',
 'step25_report':S25/'step25_report.json',
 'step25_inventory':S25/'step25_checkpoint_inventory.csv',
 'step26_report':S26/'step26_report.json',
 'step26_protocol':S26/'step26_frozen_evaluation_protocol.json',
 'step26_eligibility':S26/'step26_test_eligibility_metadata.csv',
 'assignments':S13/'step13_all_sample_assignments_NO_TEXT_OR_LABEL.csv',
 'samples':DATA/'qamic_text_samples.csv',
 'annotations':DATA/'qamic_individual_annotations.csv',
 'label_eligibility':ROOT/'outputs'/'step12_uli_protocol'/'all_uli_label_eligibility_AUDIT.csv',
}

def require(x,why):
 if not bool(x):raise RuntimeError('STEP27 FROZEN PROTOCOL FAILURE: '+str(why))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def loadj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def writej(p,obj):
 p=Path(p);temp=p.with_suffix(p.suffix+'.tmp')
 temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 temp.replace(p)
def clock():return datetime.now(timezone.utc).isoformat()

for name,path in P.items():require(path.is_file(),f'Missing {name}: {path}')
lock=loadj(P['freeze']);r25=loadj(P['step25_report'])
r26=loadj(P['step26_report']);protocol=loadj(P['step26_protocol'])
require(r25['status']=='COMPLETED_WITH_PRIMARY_CHECKPOINTS','Step 25 incomplete')
require(r26['status']=='COMPLETED_PROTOCOL_READY','Step 26 not ready')
require(protocol['status']=='PROTOCOL_READY_NO_TEST_INFERENCE','Step 26 protocol unready')
require(sha(P['freeze'])==r26['step25_lock_sha256']==protocol['source_lock_sha256'],
 'Step25 locked decision hash differs')
require(sha(P['step26_protocol'])==r26['step26_protocol_sha256'],
 'Step26 locked evaluation protocol hash changed')
require(protocol.get('no_test_tuning') is True and protocol.get('test_predictions_performed') is False,
 'Step26 source protocol does not guarantee no prior inference')
require(tuple(protocol['languages'])==LANGS and protocol['selected_method']=='fixed_weak_discount'
 and protocol['selected_seed']==42,'Frozen model selection changed')
require(tuple(lock['languages'])==LANGS and lock['selected_primary_seed']==42,
 'Step25 selected seed or languages changed')
require(r26.get('split_integrity_verified') is True and r26.get('question_semantics_verified') is True,
 'Step26 split/semantics integrity not verified')
require(protocol['decision_rule'].startswith('argmax logits'),'Unexpected decision rule')
require(sha(P['samples'])==r26['inputs_sha256']['samples'],'Source samples changed')
require(sha(P['assignments'])==r26['inputs_sha256']['assignments'],'Source ledger changed')
require(sha(P['step25_inventory'])==r26['inputs_sha256']['step25_inventory'],'Model inventory changed')
require(sha(P['annotations'])==lock['train_dev_manifest_sha256']['annotations'],
 'Individual annotation file changed')
for m in r26['test_eligibility_metadata']:
 require(int(m['strict_multiannotator_eligible_rows'])==COUNTS[m['language']],
         'Frozen heldout eligibility count changed')

# Verify checkpoint bytes BEFORE reading any heldout outcomes.
inv=pd.read_csv(P['step25_inventory'],dtype=str,keep_default_na=False)
primary=inv[inv.selected_primary_artifact.str.lower().eq('true')].copy()
require(len(primary)==2 and set(primary.language)==set(LANGS),'Exactly two locked primary models required')
checkpoints={}
for _,r in primary.iterrows():
 require(str(r.seed)=='42' and r.regime=='fixed_weak_discount',
         'Unexpected primary seed or regime')
 folder=Path(r.best_model_path);w=folder/r.model_weight_filename
 require(w.is_file(),'Missing primary weights '+str(w))
 require(sha(w)==r.model_weight_sha256==protocol['checkpoint_sha256_by_language'][r.language],
         f'{r.language}: Model weight checksum changed')
 for f in ('config.json','tokenizer_config.json'):
  require((folder/f).is_file(),f'Missing {f} in {folder}')
 checkpoints[r.language]={'model_dir':str(folder),'weight_file':str(w),
                         'weight_sha256':sha(w)}

# Pre-test input commitment. ALL IDs are chosen from label-free Step13 cohort.
ledger=pd.read_csv(P['assignments'],dtype=str,keep_default_na=False,low_memory=False)
require(ledger.sample_id.is_unique,'Step13 ledger has duplicate sample IDs')
selected={}
for lang in LANGS:
 q=ledger[(ledger.language==lang)&(ledger.question=='q2')&
          (ledger.source_split=='test')&(ledger.cohort=='STRICT_ORIGINAL_TEST_HELD_OUT')].copy()
 require(len(q)==COUNTS[lang],f'{lang}: frozen test cohort count differs')
 require(not q.quarantined.str.lower().isin(('true','1','yes')).any(),
         f'{lang}: cross-split quarantined sample selected')
 require(pd.to_numeric(q.binary_votes,errors='raise').ge(2).all(),
         f'{lang}: insufficient binary votes in test cohort')
 require(q.normalized_text_sha256.is_unique,f'{lang}: repeated test text fingerprint')
 selected[lang]=q.sort_values('sample_id').reset_index(drop=True)
require(set(selected['en'].sample_id).isdisjoint(selected['ta'].sample_id),
        'Language test sample IDs overlap')
# Digest sorted sample IDs without placing label/text into the protocol.
ids={lang:hashlib.sha256(('\n'.join(selected[lang].sample_id)+'\n').encode()).hexdigest()
     for lang in LANGS}
input_commitment={
 'project':'QAMIC-Bench','stage':'Step27 one-time frozen Uli Q2 test evaluation',
 'step25_decision_sha256':sha(P['freeze']),
 'step26_protocol_sha256':sha(P['step26_protocol']),
 'inputs_sha256':{k:sha(P[k]) for k in ('assignments','samples','annotations','label_eligibility',
                                           'step25_inventory','step26_eligibility')},
 'model_sha256':{lang:checkpoints[lang]['weight_sha256'] for lang in LANGS},
 'language_test_counts':COUNTS,
 'sorted_eligible_ids_sha256':ids,
 'question':'q2','source_split':'test','reference':'unadjudicated strict multiannotator majority',
 'selection':'fixed_weak_discount; seed=42; saved best internal-development epoch',
 'prediction':'argmax logits, class IDs 0/1; no threshold tuning',
 'model_max_length':MAX_LEN,'batch_size':MODEL_BATCH,
 'metric_plan':['accuracy','macro_f1','positive_precision','positive_recall','positive_f1',
                'confusion_matrix','macro_f1_bootstrap_95_percentile_interval'],
 'bootstrap_repetitions':BOOTSTRAP_REPS,'bootstrap_seed':BOOTSTRAP_SEED,
 'note':'This file commits test inputs and calculation rules before reading test text/labels.'
}
commit_file=OUT/'step27_pretest_commitment.json'
if commit_file.is_file():
 require(loadj(commit_file)==input_commitment,
         'Pre-test commitment changed: do not modify selected models/protocol after evaluation')
else:
 writej(commit_file,input_commitment)
print('STEP 27 PRE-TEST COMMITMENT VERIFIED:',sha(commit_file),flush=True)

# Read original source test records ONLY after the immutable commitment is established.
S=pd.read_csv(P['samples'],dtype=str,keep_default_na=False,encoding='utf-8-sig',low_memory=False)
E=pd.read_csv(P['label_eligibility'],dtype=str,keep_default_na=False,encoding='utf-8-sig',low_memory=False)
for name,df,cols in [
 ('source samples',S,{'sample_id','text','language','question','original_split'}),
 ('Step12 label eligibility',E,{'sample_id','diagnostic_target','binary_votes',
                               'normalized_text_sha256','cross_split_quarantine'})]:
 require(cols.issubset(df.columns),f'{name} missing {cols-set(df.columns)}')
 require(df.sample_id.is_unique,f'{name} has duplicate sample IDs')
from sklearn.metrics import accuracy_score, f1_score,precision_recall_fscore_support,confusion_matrix
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
require(torch.cuda.is_available(),'CUDA GPU unavailable: frozen test inference requires qamic_full CUDA environment')
DEVICE=torch.device('cuda')

# Save only pseudonymous sample IDs, proxy reference labels and predictions;
# do not export harmful source text into the research output folder.
def evaluate(lang):
 subset=selected[lang][['sample_id','language','question','source_split',
                       'normalized_text_sha256','binary_votes']].copy()
 match=S[S.sample_id.isin(set(subset.sample_id))][['sample_id','text','language','question','original_split']]
 match=match.rename(columns={'language':'source_language','question':'source_question',
                              'original_split':'source_original_split'})
 frame=subset.merge(match,on='sample_id',how='left',validate='one_to_one')
 require(frame.text.notna().all() and frame.text.str.len().gt(0).all(),
         f'{lang}: Missing test text')
 require(frame.source_language.eq(lang).all(),f'{lang}: Test text language mismatch')
 # Uli source sample files store questions as 'question_2', while the
 # frozen Step13 cohort ledger uses canonical 'q2'. Treat these as the SAME
 # question; reject any other value and do not alter sample membership.
 raw_question=frame.source_question.astype(str).str.strip().str.lower()
 canonical_question=raw_question.str.replace(r'[\s\-]+','_',regex=True)
 q2_mask=canonical_question.isin(('q2','question_2','question2','2'))
 require(q2_mask.all(),
         f'{lang}: Test text question mismatch: '+
         str(raw_question.loc[~q2_mask].value_counts().to_dict()))
 require(frame.source_original_split.str.lower().isin(('test','testing')).all(),
         f'{lang}: Test text source split mismatch')
 elig=E[E.sample_id.isin(set(subset.sample_id))].copy()
 rename={'diagnostic_target':'proxy_label','binary_votes':'eligible_votes',
         'normalized_text_sha256':'eligible_text_sha256'}
 elig=elig.rename(columns=rename)
 keep=['sample_id','proxy_label','eligible_votes','eligible_text_sha256','cross_split_quarantine']
 frame=frame.merge(elig[keep],on='sample_id',how='left',validate='one_to_one')
 require(len(frame)==COUNTS[lang],'Eligible join changed test sample count')
 require(frame.proxy_label.isin(['0','1']).all(),f'{lang}: Missing binary proxy reference')
 require(frame.eligible_text_sha256.eq(frame.normalized_text_sha256).all(),
         f'{lang}: Test normalized text hash mismatch')
 require(frame.eligible_votes.eq(frame.binary_votes).all(),
         f'{lang}: Test vote counts mismatch')
 require(~frame.cross_split_quarantine.str.lower().isin(('true','1','yes')).any(),
         f'{lang}: Quarantined records present')
 frame=frame.sort_values('sample_id').reset_index(drop=True)
 require(hashlib.sha256(('\n'.join(frame.sample_id)+'\n').encode()).hexdigest()==ids[lang],
         f'{lang}: committed eligible sample IDs changed')
 model_dir=checkpoints[lang]['model_dir']
 tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,use_fast=True)
 model=AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True).to(DEVICE)
 require(int(model.config.num_labels)==2,f'{lang}: Classifier head is not binary')
 model.eval()
 predictions=[]
 with torch.inference_mode():
  for start in range(0,len(frame),MODEL_BATCH):
   texts=frame.text.iloc[start:start+MODEL_BATCH].tolist()
   enc=tokenizer(texts,max_length=MAX_LEN,truncation=True,padding='max_length',
                 return_tensors='pt')
   enc={k:v.to(DEVICE) for k,v in enc.items()}
   logits=model(**enc).logits
   require(logits.shape[1]==2,f'{lang}: Invalid model output shape')
   predictions.extend(logits.argmax(dim=-1).cpu().numpy().astype(int).tolist())
  
 y=frame.proxy_label.astype(int).to_numpy()
 pred=np.asarray(predictions,dtype=int)
 require(len(y)==len(pred)==COUNTS[lang],f'{lang}: Evaluation count mismatch')
 require(set(pred.tolist()).issubset({0,1}),f'{lang}: Nonbinary model prediction')
 accuracy=float(accuracy_score(y,pred))
 macro=float(f1_score(y,pred,labels=[0,1],average='macro',zero_division=0))
 prec,rec,pos_f1,_=precision_recall_fscore_support(y,pred,labels=[1],zero_division=0)
 cm=confusion_matrix(y,pred,labels=[0,1]).tolist()
 # Paired resampling: y and prediction are resampled using the same rows.
 rng=np.random.default_rng(BOOTSTRAP_SEED+(0 if lang=='en' else 1000))
 boots=[]
 for _ in range(BOOTSTRAP_REPS):
  draw=rng.integers(0,len(y),size=len(y))
  boots.append(f1_score(y[draw],pred[draw],labels=[0,1],average='macro',zero_division=0))
 lo,hi=np.quantile(boots,[.025,.975]).tolist()
 # Prediction file contains no text; write fully before committing result.
 output=frame[['sample_id','language','question','normalized_text_sha256']].copy()
 output['proxy_majority_reference']=y
 output['prediction']=pred
 pred_path=OUT/f'step27_{lang}_frozen_predictions_NO_TEXT.csv'
 output.to_csv(pred_path,index=False)
 result={'language':lang,'question':'q2','status':'COMPLETED','n_eligible':len(y),
         'positive_proxy_reference_count':int(sum(y)),'negative_proxy_reference_count':int(len(y)-sum(y)),
         'accuracy':accuracy,'macro_f1':macro,'positive_precision':float(prec[0]),
         'positive_recall':float(rec[0]),'positive_f1':float(pos_f1[0]),
         'confusion_matrix_labels_0_1':cm,'bootstrap_macro_f1_95_percentile_ci':[float(lo),float(hi)],
         'bootstrap_repetitions':BOOTSTRAP_REPS,'prediction_csv_sha256':sha(pred_path),
         'selected_model_sha256':checkpoints[lang]['weight_sha256'],
         'pretest_commitment_sha256':sha(commit_file),
         'evaluation_reference':'Unadjudicated multiannotator majority, not gold',
         'test_predictions_used_for_tuning':False,'created_utc':clock()}
 writej(OUT/f'step27_{lang}_result.json',result)
 del model, tokenizer
 gc.collect();torch.cuda.empty_cache()
 return result

result_list=[]
for lang in LANGS:
 prior=OUT/f'step27_{lang}_result.json'
 csv=OUT/f'step27_{lang}_frozen_predictions_NO_TEXT.csv'
 if prior.exists():
  result=loadj(prior)
  require(csv.is_file() and sha(csv)==result.get('prediction_csv_sha256'),
          f'{lang}: Stored predictions changed after first evaluation')
  require(result.get('pretest_commitment_sha256')==sha(commit_file),
          f'{lang}: Original evaluation commitment differs')
  require(result.get('selected_model_sha256')==checkpoints[lang]['weight_sha256'],
          f'{lang}: Recorded checkpoint differs')
  require(result.get('status')=='COMPLETED' and result.get('n_eligible')==COUNTS[lang],
          f'{lang}: Previously committed result incomplete')
  print('SKIP already frozen language test:',lang,flush=True)
 else:
  require(not csv.exists(),f'{lang}: Predictions exist without committed result; do not overwrite. Inspect before recovery.')
  print('Evaluating frozen original-test partition:',lang,COUNTS[lang],flush=True)
  result=evaluate(lang)
  print(lang,'macro-F1',result['macro_f1'],'95% bootstrap CI',result['bootstrap_macro_f1_95_percentile_ci'],flush=True)
 result_list.append(result)

summary=pd.DataFrame([{k:v for k,v in r.items() if k in {
  'language','n_eligible','positive_proxy_reference_count','negative_proxy_reference_count',
  'accuracy','macro_f1','positive_precision','positive_recall','positive_f1'}} for r in result_list])
summary.to_csv(OUT/'step27_final_test_summary.csv',index=False)
report={'project':'QAMIC-Bench','stage':'Step27 one-time frozen original Uli Q2 held-out evaluation',
        'status':'COMPLETED','created_utc':clock(),'test_records_evaluated':int(summary.n_eligible.sum()),
        'languages':list(LANGS),'frozen_method':'fixed_weak_discount','seed':42,
        'pretest_commitment_sha256':sha(commit_file),
        'step26_protocol_sha256':sha(P['step26_protocol']),
        'per_language':result_list,'no_training_or_test_tuning':True,
        'test_reference':'unadjudicated multiannotator majority (not gold)',
        'limitations':['Eligible Q2 test is a strict subset; results do not represent excluded examples.',
          'Uli Q2 is distinct from EDOS sexism; these are not cross-language transfer experiments.',
          'Only seed-42 preselected checkpoints evaluated; internal-development model selection was exploratory.',
          'Bootstrap intervals quantify test-sample variability conditional on a fixed model, not seed uncertainty.']}
writej(OUT/'step27_report.json',report)
print('STEP 27 COMPLETED. Upload step27_report.json and step27_final_test_summary.csv',flush=True)
print(summary.to_string(index=False),flush=True)
