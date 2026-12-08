# -*- coding: utf-8 -*-
"""QAMIC-Bench Step 9 — development-only robustness challenge and optional frozen-model inference.

Requires EDOS development manifest from Step 4. Never trains, selects on test,
or alters any frozen artifact. If a fine-tuned DistilBERT checkpoint is missing,
generates the prospective challenge and reports evaluation as BLOCKED.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, re, random
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('QAMIC_ROOT', r'E:\QAMIC_Bench_Full_Research'))
DEV_PATH = ROOT/'outputs'/'step4_benchmark'/'edos_dev_eligible.csv'
STEP5 = ROOT/'outputs'/'step5_edos_baselines'
OUT = ROOT/'outputs'/'step9_dev_robustness'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
MAX_LENGTH = 192
BATCH_SIZE = 16
# Explicit override if automatic checkpoint discovery does not work:
# Set QAMIC_DISTILBERT_CHECKPOINT to a saved, FINE-TUNED checkpoint directory.
CHECKPOINT_OVERRIDE = os.environ.get('QAMIC_DISTILBERT_CHECKPOINT','').strip()


def sha(path):
    digest = hashlib.sha256()
    with open(path,'rb') as handle:
        for chunk in iter(lambda:handle.read(1 << 20),b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(data,path):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str),encoding='utf-8')


def metric_dict(y_true,y_pred):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
    return dict(n=len(y_true), accuracy=float(accuracy_score(y_true,y_pred)),
                macro_f1=float(f1_score(y_true,y_pred,average='macro',zero_division=0)),
                positive_precision=float(precision_score(y_true,y_pred,pos_label=1,zero_division=0)),
                positive_recall=float(recall_score(y_true,y_pred,pos_label=1,zero_division=0)),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def transforms(s):
    # Deterministic text perturbations intended to preserve meaning; not a guarantee.
    # Whitespace normalization, casing and redundant spacing test formatting sensitivity.
    one = ' '.join(s.split())
    two = s.upper()
    # Extra spaces around ordinary spaces, leaving tokens in their original order.
    three = re.sub(r'(?<=\S) (?=\S)', '   ',one)
    return {'normalized_whitespace':one,'uppercase':two,
            'expanded_spaces':three}


print('='*72)
print('QAMIC-BENCH — STEP 9 DEVELOPMENT-SPLIT ROBUSTNESS CHALLENGE')
print('='*72)
if not DEV_PATH.is_file():
    raise FileNotFoundError(f'Development manifest missing: {DEV_PATH}')
dev = pd.read_csv(DEV_PATH,dtype={'sample_id':'str'},low_memory=False)
needed = {'sample_id','text','benchmark_target'}
if not needed.issubset(dev.columns):
    raise ValueError(f'Development manifest missing: {sorted(needed-set(dev.columns))}')
if dev.sample_id.isna().any() or dev.sample_id.duplicated().any():
    raise ValueError('Sample IDs must be non-null and unique')
if dev.text.isna().any():
    raise ValueError('Source text contains null values')
if not set(pd.to_numeric(dev.benchmark_target,errors='raise').unique()).issubset({0,1}):
    raise ValueError('Expected binary EDOS benchmark labels')
if len(dev)!=2000:
    print(f'WARNING: expected 2000 EDOS development records; found {len(dev)}')

# Challenge membership and transformations are fixed independent of any model output.
rows=[]
for sample in dev[['sample_id','text','benchmark_target']].sort_values('sample_id').itertuples(index=False):
    source_id,source_text,label = str(sample.sample_id),str(sample.text),int(sample.benchmark_target)
    for kind,edited in transforms(source_text).items():
        rows.append(dict(source_sample_id=source_id,transform=kind,
                         original_text=source_text,transformed_text=edited,
                         original_development_label=label,
                         changed=int(edited!=source_text),
                         label_invariance_verified=False,
                         eligibility='CANDIDATE_UNVERIFIED'))
challenge = pd.DataFrame(rows)
challenge_path = OUT/'step9_dev_perturbation_candidates.csv'
challenge.to_csv(challenge_path,index=False,encoding='utf-8-sig')
print('Created candidate perturbations:',len(challenge))
print('Changed candidate texts:',int(challenge.changed.sum()))

# Deliberately no test files are read, and no test data is used for selection.
summary = challenge.groupby('transform',as_index=False).agg(
    candidate_count=('source_sample_id','size'),changed_count=('changed','sum'))
summary.to_csv(OUT/'step9_transform_summary.csv',index=False)

# Locate only a locally saved fine-tuned classification checkpoint.
def valid_checkpoint(p):
    return (p.is_dir() and (p/'config.json').exists() and
            any((p/x).exists() for x in ('model.safetensors','pytorch_model.bin')))

candidates=[]
if CHECKPOINT_OVERRIDE:
    ckpt = Path(CHECKPOINT_OVERRIDE)
    if not valid_checkpoint(ckpt):
        raise FileNotFoundError('QAMIC_DISTILBERT_CHECKPOINT does not contain a local model')
    candidates=[ckpt]
else:
    if STEP5.exists():
        for path in STEP5.rglob('config.json'):
            p=path.parent
            if valid_checkpoint(p):
                candidates.append(p)
    candidates=sorted(set(candidates),key=lambda p:str(p))

protocol = {
    'project':'QAMIC-Bench','stage':'Step 9 — Development-only robustness stress test',
    'created_utc':datetime.now(timezone.utc).isoformat(),
    'dataset':'EDOS','source_split':'development','development_samples':int(len(dev)),
    'candidate_rows':int(len(challenge)),'candidate_texts_changed':int(challenge.changed.sum()),
    'fixed_transformations':list(transforms('example text').keys()),
    'candidate_label_invariance':'NOT_HUMAN_VERIFIED',
    'external_dataset_used':False,'independent_external_robustness_established':False,
    'test_set_used':False,'retraining_performed':False,
    'dev_manifest_sha256':sha(DEV_PATH),
    'challenge_sha256':sha(challenge_path),
    'checkpoint_candidates':[str(p) for p in candidates],
    'checkpoint_used':None,'inference_status':'NOT_RUN',
    'limitations':[
        'This uses EDOS development data, not a new independent external dataset.',
        'Text transformations are pre-specified formatting changes, not linguistic adversarial evaluation.',
        'Meaning/label invariance has not been independently validated.',
        'Post-hoc development diagnostics cannot substantiate cross-language or multimodal robustness.',
        'Do not change frozen models based on these outcomes or retroactively tune on test data.'
    ]
}

# Do not silently pick among multiple checkpoints: selecting by filename could pick
# a nonfinal epoch. Explicit override permits a validated checkpoint choice.
checkpoint = candidates[0] if len(candidates)==1 else None
if not candidates:
    protocol['inference_status']='BLOCKED_NO_FINETUNED_CHECKPOINT'
elif len(candidates)>1:
    protocol['inference_status']='BLOCKED_MULTIPLE_CHECKPOINTS_REQUIRE_EXPLICIT_SELECTION'
else:
    protocol['checkpoint_used']=str(checkpoint)

if checkpoint is not None:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if not torch.cuda.is_available():
        print('CUDA unavailable: frozen-model inference will use CPU, without training.')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # Do not permit unintentional fetch of base untrained model.
    tokenizer_dir=checkpoint
    if not any((checkpoint/x).exists() for x in ('tokenizer.json','vocab.txt')):
        # Base DistilBERT tokenizer is deterministic and may be fetched separately.
        # Inference is blocked rather than assuming an unverified tokenizer.
        protocol['inference_status']='BLOCKED_TOKENIZER_MISSING_IN_CHECKPOINT'
    else:
        model=AutoModelForSequenceClassification.from_pretrained(
            str(checkpoint),local_files_only=True).to(device)
        tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_dir),local_files_only=True)
        if int(model.config.num_labels)!=2:
            raise ValueError('Saved model is not a two-class classifier')
        model.eval()
        def predict(texts):
            predictions=[];scores=[]
            for start in range(0,len(texts),BATCH_SIZE):
                part=texts[start:start+BATCH_SIZE]
                encoded=tokenizer(part,truncation=True,padding=True,max_length=MAX_LENGTH,
                                  return_tensors='pt').to(device)
                with torch.inference_mode():
                    logits=model(**encoded).logits
                    proba=torch.softmax(logits,dim=1)
                predictions.extend(proba.argmax(dim=1).cpu().numpy().tolist())
                scores.extend(proba[:,1].cpu().numpy().tolist())
            return np.asarray(predictions),np.asarray(scores)

        source=dev[['sample_id','text','benchmark_target']].sort_values('sample_id')
        original_pred,original_scores=predict(source.text.astype(str).tolist())
        original = pd.DataFrame(dict(source_sample_id=source.sample_id.to_numpy(),
                                     y_true=source.benchmark_target.astype(int).to_numpy(),
                                     original_pred=original_pred,
                                     original_score=original_scores))
        pert_pred,pert_scores=predict(challenge.transformed_text.astype(str).tolist())
        evaluation=challenge[['source_sample_id','transform','changed','original_development_label']].copy()
        evaluation['perturbed_pred']=pert_pred
        evaluation['perturbed_score']=pert_scores
        evaluation=evaluation.merge(original,on='source_sample_id',how='left',validate='many_to_one')
        evaluation['prediction_changed']=evaluation.original_pred.ne(evaluation.perturbed_pred)
        evaluation['original_correct']=evaluation.original_pred.eq(evaluation.y_true)
        evaluation['perturbed_correct']=evaluation.perturbed_pred.eq(evaluation.y_true)
        evaluation.to_csv(OUT/'step9_dev_model_predictions.csv',index=False)
        originals=metric_dict(original.y_true.to_numpy(),original.original_pred.to_numpy())
        per_transform=[]
        for name,group in evaluation.groupby('transform',sort=True):
            metrics=metric_dict(group.y_true.to_numpy(),group.perturbed_pred.to_numpy())
            metrics.update({'transform':name,
                            'prediction_flip_rate':float(group.prediction_changed.mean()),
                            'changed_texts':int(group.changed.sum()),
                            'label_invariance_verified':False})
            per_transform.append(metrics)
        pd.DataFrame(per_transform).to_csv(OUT/'step9_dev_robustness_metrics.csv',index=False)
        protocol['inference_status']='COMPLETED_DEV_ONLY'
        protocol['device']=str(device)
        protocol['checkpoint_sha256']=sha(checkpoint/('model.safetensors' if (checkpoint/'model.safetensors').exists() else 'pytorch_model.bin'))
        protocol['original_dev_metrics']=originals
        protocol['perturbed_dev_metrics']=per_transform
        print('Development split robustness evaluation complete (not external validation).')

write_json(protocol,OUT/'step9_report.json')
print('Status:',protocol['inference_status'])
if len(candidates)>1:
    print('Multiple checkpoints found. Set QAMIC_DISTILBERT_CHECKPOINT to the FINAL development-selected checkpoint:')
    for c in candidates: print('  ',c)
if not candidates:
    print('No saved fine-tuned DistilBERT checkpoint found under:',STEP5)
    print('Candidate challenge created. Inference cannot run without the saved checkpoint.')
print('Output directory:',OUT)
print('Upload step9_report.json and step9_transform_summary.csv for review.')
