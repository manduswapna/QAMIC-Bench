"""QAMIC-Bench Step 15: gated, resumable XLM-R English Q2 development experiment.

Only trains when an investigator-signed approval JSON passes all checks.
Never reads original Uli test examples. Source labels are provisional, NOT gold.
Runs two fixed regimes: strict-only vs strict+single-vote weak training.
"""
from __future__ import annotations
import os, sys, json, hashlib, math, random, shutil, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
S13 = ROOT/'outputs'/'step13_weak_label_feasibility'
S14 = ROOT/'outputs'/'step14_multilingual_gpu_readiness'
OUT = ROOT/'outputs'/'step15_xlmr_en_q2'
OUT.mkdir(parents=True, exist_ok=True)
APPROVAL = OUT/'investigator_training_approval.json'
REPORT = OUT/'step15_report.json'
MODEL = 'xlm-roberta-base'
LANG, QUESTION = 'en', 'q2'
EPOCHS, LENGTH, BATCH, ACCUM, LR, WD, SEED = 3,128,2,8,2e-5,0.01,42
FILES = {'strict_train':S13/'CANDIDATE_strict_internal_train.csv',
         'weak_train':S13/'CANDIDATE_weak_train_only.csv',
         'strict_dev':S13/'CANDIDATE_strict_internal_dev.csv'}

# A successful Step 15 run must never silently imply that approvals occurred.
def utcnow(): return datetime.now(timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def jload(path):
    with open(path,encoding='utf-8-sig') as f: return json.load(f)
def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)
def record(status,**kwargs):
    write_json(REPORT,{'project':'QAMIC-Bench','stage':'Step 15 — XLM-R English Q2',
                       'created_utc':utcnow(),'status':status,
                       'language':LANG,'question':QUESTION,
                       'model_training_completed':status=='COMPLETED',
                       'original_test_accessed':False,
                       'not_gold_labels':True,**kwargs})

# --------------------------------------------------------------
# OFFICIAL DATASET RELEASE / LICENSE VERIFICATION
# Checks public repository metadata and compares bytes of local
# raw CSV files to the publisher's Git blob hashes. Never modifies
# source files or confuses CC BY terms with investigator approval.
# --------------------------------------------------------------
def git_blob_hash(path):
    h = hashlib.sha1()
    size = path.stat().st_size
    h.update(('blob '+str(size)+'\0').encode('ascii'))
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def official_release_audit():
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError, URLError
    import base64
    official = 'https://github.com/tattle-made/uli_dataset'
    api = 'https://api.github.com/repos/tattle-made/uli_dataset'
    audit = {
        'audit_date_utc': utcnow(), 'official_repository_url':official,
        'publisher_paper_url':'https://aclanthology.org/2024.woah-1.16/',
        'license_page_url':official+'/blob/main/LICENSE',
        'reported_publisher_license':'CC BY 4.0',
        'remote_access_status':'NOT_CHECKED',
        'repository_commit_sha':None,'license_text_verified_online':False,
        'local_raw_source_match':False,'matched_files':[],
        'local_raw_csv_files_examined':0,
        'local_dataset_provenance_confirmed':False,
        'human_review_still_required':True,
        'research_training_authorized':False,
        'warnings':[]
    }
    def fetch_json(url):
        req=Request(url,headers={
            'User-Agent':'QAMIC-Bench-reproducibility-audit/1.0',
            'Accept':'application/vnd.github+json'})
        with urlopen(req,timeout=20) as res:
            return json.load(res)
    try:
        repo=fetch_json(api)
        branch=repo['default_branch']
        branch_info=fetch_json(api+'/branches/'+branch)
        commit=branch_info['commit']['sha']
        audit['repository_commit_sha']=commit
        license_info=fetch_json(api+'/contents/LICENSE?ref='+commit)
        encoded=license_info.get('content','')
        license_text=base64.b64decode(encoded).decode('utf-8','replace')
        audit['license_text_verified_online']=('CC BY 4.0' in license_text.upper())
        tree=fetch_json(api+'/git/trees/'+commit+'?recursive=1')
        if tree.get('truncated'):
            raise RuntimeError('GitHub file tree truncated; match cannot be trusted')
        sha_to_paths={}
        for item in tree.get('tree',[]):
            if item.get('type')=='blob' and str(item.get('path','')).lower().endswith('.csv'):
                sha_to_paths.setdefault(item['sha'],[]).append(item['path'])
        audit['remote_csv_file_count']=sum(map(len,sha_to_paths.values()))
        audit['remote_access_status']='SUCCESS'
        # Source material is expected under data/raw; processed manifests do not prove origin.
        candidate_dirs=[ROOT/'data'/'raw', ROOT/'data'/'original', ROOT/'data'/'source']
        raw=[]
        for directory in candidate_dirs:
            if directory.is_dir():
                raw.extend(p for p in directory.rglob('*.csv') if p.is_file())
        # Also check shallow download folders for raw sources; exclude processed/results.
        for directory in [ROOT/'data',ROOT/'datasets']:
            if directory.is_dir():
                raw.extend(p for p in directory.glob('*.csv') if p.is_file())
        raw=sorted(set(raw))
        audit['local_raw_csv_files_examined']=len(raw)
        for p in raw:
            blob=git_blob_hash(p)
            if blob in sha_to_paths:
                audit['matched_files'].append({
                    'local_path':str(p.relative_to(ROOT)),
                    'official_repository_paths':sha_to_paths[blob],
                    'git_blob_sha1':blob,'sha256':digest(p)})
        audit['local_raw_source_match']=bool(audit['matched_files'])
        audit['local_dataset_provenance_confirmed']=(
            audit['license_text_verified_online'] and audit['local_raw_source_match'])
        if not raw:
            audit['warnings'].append('No original raw CSV files located; processed data cannot prove download provenance')
        elif not audit['matched_files']:
            audit['warnings'].append('No byte-identical raw CSV matches to publisher repository; source/version unverified')
        if not audit['license_text_verified_online']:
            audit['warnings'].append('Current repository license text could not be confirmed as CC BY 4.0')
    except Exception as e:
        audit['remote_access_status']='UNAVAILABLE'
        audit['warnings'].append(f'GitHub metadata unavailable: {type(e).__name__}: {e}')
    write_json(OUT/'official_uli_release_verification.json',audit)
    print('Dataset verification:',audit['remote_access_status'],
          '| publisher license checked:',audit['license_text_verified_online'],
          '| raw matching files:',len(audit['matched_files']))
    return audit

release_audit=official_release_audit()

template={
 'dataset_source_version':'',
 'dataset_provider_terms_url':'',
 'license_and_intended_research_use_verified':False,
 'quarantined_overlap_policy_reviewed':False,
 'weak_single_annotator_training_policy_approved':False,
 'strict_majority_labels_are_not_gold_acknowledged':False,
 'development_selection_and_no_test_tuning_approved':False,
 'approved_for_en_q2_experiment':False,
 'investigator_name':'',
 'approval_date_utc':'',
 'notes':'This must reflect actual review. Do not claim approval until verified.'}
if not APPROVAL.exists():
    write_json(APPROVAL,template)
    record('BLOCKED_APPROVAL_REQUIRED',approval_file=str(APPROVAL),
           message='Review dataset use terms and the experimental protocol. No training started.')
    print('STEP 15 IS SAFELY BLOCKED. Investigator approval template created:',APPROVAL)
    print('Complete it truthfully after review and run the SAME notebook again. No data changed.')
    raise RuntimeError('Training safely paused: review approval and provenance evidence before GPU fitting.')

approval=jload(APPROVAL)
flags=['license_and_intended_research_use_verified',
       'quarantined_overlap_policy_reviewed',
       'weak_single_annotator_training_policy_approved',
       'strict_majority_labels_are_not_gold_acknowledged',
       'development_selection_and_no_test_tuning_approved',
       'approved_for_en_q2_experiment']
missing=[k for k in flags if approval.get(k) is not True]
required_strings=['dataset_source_version','dataset_provider_terms_url',
                  'investigator_name','approval_date_utc']
missing += [k for k in required_strings if not str(approval.get(k,'')).strip()]
if not release_audit['local_dataset_provenance_confirmed']:
    missing.append('automated_local_raw_source_verification')
if missing:
    record('BLOCKED_APPROVAL_INCOMPLETE',missing_approvals=missing,
           source_audit_file=str(OUT/'official_uli_release_verification.json'))
    print('NOT AUTHORIZED FOR TRAINING: missing fields:',missing)
    raise RuntimeError('Training safely paused: review approval and provenance evidence before GPU fitting.')

# Read and verify ONLY Step 13 original-training derived manifests and Step 14 metadata.
report14=jload(S14/'step14_report.json')
report13=jload(S13/'step13_report.json')
if report14.get('train_dev_exact_hash_overlap')!=0 or report13.get('global_train_dev_hash_overlap')!=0:
    raise RuntimeError('Prior train/development split-integrity gate failed.')
expected=report14['input_sha256']
for name,path in FILES.items():
    if not path.exists(): raise FileNotFoundError(path)
    key=path.name
    if expected.get(key)!=digest(path):
        raise RuntimeError(f'Candidate data hash mismatch: {key}')

needed=['sample_id','text','language','question','source_split','diagnostic_target',
        'binary_votes','normalized_text_sha256','cohort','label_provenance',
        'approved_for_model_training']
frames={name:pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
        for name,path in FILES.items()}
for name,frame in frames.items():
    if set(needed)-set(frame.columns): raise RuntimeError(f'Missing columns: {name}')
    frame=frame[(frame.language==LANG)&(frame.question==QUESTION)].copy()
    if frame.sample_id.duplicated().any() or not len(frame):
        raise RuntimeError(f'Duplicate or empty candidate: {name}')
    if not frame.source_split.eq('train').all(): raise RuntimeError('Non-training source split')
    if not frame.diagnostic_target.isin(['0','1']).all(): raise RuntimeError('Nonbinary target')
    if not frame.approved_for_model_training.str.lower().eq('false').all():
        raise RuntimeError('Input manifests unexpectedly modified from candidate state')
    expected_status='SINGLE_ANNOTATOR_WEAK' if name=='weak_train' else 'MULTIANNOTATOR_MAJORITY_NOT_GOLD'
    if not frame.label_provenance.eq(expected_status).all(): raise RuntimeError('Label provenance mismatch')
    counts=pd.to_numeric(frame.binary_votes,errors='raise')
    if not (counts.eq(1) if name=='weak_train' else counts.ge(2)).all():
        raise RuntimeError('Vote provenance mismatch')
    frames[name]=frame.sort_values('sample_id').reset_index(drop=True)

sets={k:set(f.normalized_text_sha256) for k,f in frames.items()}
if (sets['strict_train']|sets['weak_train']) & sets['strict_dev']:
    raise RuntimeError('Train-development hash overlap')
allids=[set(f.sample_id) for f in frames.values()]
if any(allids[i]&allids[j] for i in range(3) for j in range(i+1,3)):
    raise RuntimeError('Sample ID overlap')
if min(frames['strict_dev'].diagnostic_target.value_counts().reindex(['0','1'],fill_value=0))<5:
    raise RuntimeError('Insufficient development per-class counts')

# Lock task data before experiment; no test partitions are accessed.
input_hashes={k:digest(path) for k,path in FILES.items()}
protocol={'experiment':'en_q2_xlmr_strict_vs_weak','language':'en','question':'q2',
          'source_test_used':False,'label_status':'diagnostic majority or single-vote weak',
          'seed':SEED,'pretrained_model':MODEL,'epochs':EPOCHS,'max_length':LENGTH,
          'microbatch':BATCH,'gradient_accumulation':ACCUM,'learning_rate':LR,
          'weight_decay':WD,'selection':'development macro-F1; one checkpoint per regime',
          'data_hashes':input_hashes,'approval_sha256':digest(APPROVAL),
          'repository_commit_sha':release_audit['repository_commit_sha'],
          'regimes':['strict_only','strict_plus_weak']}
lock_path=OUT/'experiment_lock.json'
if lock_path.exists() and jload(lock_path)!=protocol:
    raise RuntimeError('Experiment lock differs from existing: use new folder or restore originals.')
write_json(lock_path,protocol)

import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix

if not torch.cuda.is_available():
    record('BLOCKED_CUDA_UNAVAILABLE',input_hashes=input_hashes)
    raise RuntimeError('CUDA is required for Step 15; check qamic_full Jupyter kernel.')
print('GPU:',torch.cuda.get_device_name(0),'Torch:',torch.__version__)
torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
torch.cuda.manual_seed_all(SEED)
device=torch.device('cuda:0')
tokenizer=AutoTokenizer.from_pretrained(MODEL,use_fast=True)

class Examples(Dataset):
    def __init__(self,frame):
        self.frame=frame.reset_index(drop=True)
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        row=self.frame.iloc[i]
        x=tokenizer(str(row.text),truncation=True,padding='max_length',
                    max_length=LENGTH,return_tensors='pt')
        return {**{k:v.squeeze(0) for k,v in x.items()},
                'labels':torch.tensor(int(row.diagnostic_target),dtype=torch.long)}

def loader(frame,shuffle=False):
    return DataLoader(Examples(frame),batch_size=BATCH,shuffle=shuffle,
                      num_workers=0,pin_memory=True)

def evaluate(model,data_loader):
    model.eval();ys=[];pred=[];probs=[]
    with torch.no_grad():
        for batch in data_loader:
            labels=batch.pop('labels')
            data={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=True):
                logits=model(**data).logits
            p=torch.softmax(logits.float(),dim=-1)[:,1].cpu().numpy().tolist()
            ys.extend(labels.numpy().tolist());probs.extend(p)
            pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
    return {'accuracy':float(accuracy_score(ys,pred)),
            'macro_f1':float(f1_score(ys,pred,average='macro',zero_division=0)),
            'positive_f1':float(f1_score(ys,pred,pos_label=1,zero_division=0)),
            'confusion_matrix':confusion_matrix(ys,pred,labels=[0,1]).tolist(),
            'n':len(ys)},np.array(ys),np.array(pred),np.array(probs)

all_results=[]
for regime in protocol['regimes']:
    print('\n=== Training regime:',regime,'===',flush=True)
    work=OUT/regime;work.mkdir(parents=True,exist_ok=True)
    train=(frames['strict_train'] if regime=='strict_only' else
           pd.concat([frames['strict_train'],frames['weak_train']],ignore_index=True))
    dev=frames['strict_dev']
    train_loader=loader(train,shuffle=True);dev_loader=loader(dev)
    history_path=work/'training_history.csv'
    last_checkpoint=work/'last_checkpoint.pt'
    best_dir=work/'best_model'
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    total_steps=EPOCHS*math.ceil(len(train_loader)/ACCUM)
    scheduler=get_linear_schedule_with_warmup(optimizer,
              num_warmup_steps=max(1,int(total_steps*0.06)),num_training_steps=total_steps)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    hist=[];start=1;best=-1.0;best_epoch=None
    if last_checkpoint.exists():
        ck=torch.load(last_checkpoint,map_location='cpu',weights_only=False)
        if ck.get('protocol')!=protocol:raise RuntimeError('Checkpoint protocol mismatch')
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        hist=ck['history'];start=ck['epoch']+1;best=ck['best_f1'];best_epoch=ck['best_epoch']
        if 'torch_rng' in ck: torch.set_rng_state(ck['torch_rng'])
        if 'numpy_rng' in ck: np.random.set_state(ck['numpy_rng'])
        if 'python_rng' in ck: random.setstate(ck['python_rng'])
        if 'cuda_rng' in ck: torch.cuda.set_rng_state_all(ck['cuda_rng'])
        print('Resuming from completed epoch',ck['epoch'])
    for epoch in range(start,EPOCHS+1):
        model.train();optimizer.zero_grad(set_to_none=True);total_loss=0.0;batch_count=0
        for b,batch in enumerate(train_loader):
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=True):
                loss=model(**batch).loss
            scaler.scale(loss/ACCUM).backward()
            total_loss+=float(loss.detach());batch_count+=1
            if (b+1)%ACCUM==0 or b+1==len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(optimizer);scaler.update();scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (b+1)%250==0:
                print(f'{regime} epoch {epoch}/{EPOCHS} batch {b+1}/{len(train_loader)}',flush=True)
        metrics,_,_,_=evaluate(model,dev_loader)
        row={'regime':regime,'epoch':epoch,'mean_training_loss':total_loss/max(1,batch_count),
             'dev_macro_f1':metrics['macro_f1'],'dev_accuracy':metrics['accuracy'],
             'dev_positive_f1':metrics['positive_f1'],'train_n':len(train),'dev_n':len(dev)}
        hist.append(row)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];best_epoch=epoch
            model.save_pretrained(best_dir,safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
            write_json(work/'best_dev_metrics.json',{'regime':regime,'epoch':epoch,**metrics})
        # Checkpoint is saved at END of each epoch, providing epoch-level recovery.
        ck={'protocol':protocol,'epoch':epoch,'model':model.state_dict(),
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'scaler':scaler.state_dict(),'history':hist,'best_f1':best,
            'best_epoch':best_epoch,'torch_rng':torch.get_rng_state(),
            'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
            'cuda_rng':torch.cuda.get_rng_state_all()}
        tmp=work/'checkpoint_temp.pt';torch.save(ck,tmp);tmp.replace(last_checkpoint)
        pd.DataFrame(hist).to_csv(history_path,index=False)
        print(f'{regime}: epoch {epoch}, dev macro-F1={metrics["macro_f1"]:.4f}; '
              f'best epoch={best_epoch}',flush=True)
    if not (best_dir/'config.json').exists():raise RuntimeError('Best model missing')
    best_metrics=jload(work/'best_dev_metrics.json')
    all_results.append({'regime':regime,'train_samples':len(train),
                        'dev_samples':len(dev),'best_epoch':best_epoch,
                        'dev_macro_f1':best_metrics['macro_f1'],
                        'dev_accuracy':best_metrics['accuracy'],
                        'dev_positive_f1':best_metrics['positive_f1']})
    del model,optimizer,scheduler,scaler
    torch.cuda.empty_cache()

pd.DataFrame(all_results).to_csv(OUT/'step15_dev_model_comparison.csv',index=False)
record('COMPLETED',device=str(device),gpu=torch.cuda.get_device_name(0),
       dataset_source_version=approval['dataset_source_version'],
       approval_sha256=digest(APPROVAL),manifest_sha256=input_hashes,
       regimes=all_results,trained_only_on_original_train=True,
       selection_only_on_internal_development=True,
       external_generalization_established=False,
       multiannotator_majority_not_gold=True,
       notes='Two regimes on English Q2 only; no source test or Hindi/Tamil evaluation.')
print('\nSTEP 15 COMPLETED — DEVELOPMENT RESULTS ONLY')
print(pd.DataFrame(all_results).to_string(index=False))
print('Upload:',REPORT,'and',OUT/'step15_dev_model_comparison.csv')
